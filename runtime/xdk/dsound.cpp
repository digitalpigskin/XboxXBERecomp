// DirectSound (XDK 5849) on a host software mixer. Buffers and streams are read from guest memory as they play.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "audio/audio.h"
#include "core/env.h"
#include "xbe/xbe.h"
#include "xdk/hle.h"
#include "xdk/layout.h"

using namespace kernel;

namespace kernel {
extern const xbe::Image* g_image;
}
namespace dispatch {
X86Func* Find(uint32_t guest);
}

// configs written before the SDK knew the name
#ifndef SYM_IDirectSound_SynchPlayback
#define SYM_IDirectSound_SynchPlayback FFFFFF00
#define HAS_IDirectSound_SynchPlayback 0
#endif
#ifndef SYM_IDirectSound_DownloadEffectsImage
#define SYM_IDirectSound_DownloadEffectsImage FFFFFF01
#define HAS_IDirectSound_DownloadEffectsImage 0
#endif
#ifndef SYM_IDirectSound_GetEffectData
#define SYM_IDirectSound_GetEffectData FFFFFF02
#define HAS_IDirectSound_GetEffectData 0
#endif
#ifndef SYM_IDirectSound_CommitEffectData
#define SYM_IDirectSound_CommitEffectData FFFFFF03
#define HAS_IDirectSound_CommitEffectData 0
#endif
#ifndef SYM_IDirectSound_GetOutputLevels
#define SYM_IDirectSound_GetOutputLevels FFFFFF04
#define HAS_IDirectSound_GetOutputLevels 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetPlayRegion
#define SYM_IDirectSoundBuffer_SetPlayRegion FFFFFF05
#define HAS_IDirectSoundBuffer_SetPlayRegion 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetAllParameters
#define SYM_IDirectSoundBuffer_SetAllParameters FFFFFF06
#define HAS_IDirectSoundBuffer_SetAllParameters 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetFormat
#define SYM_IDirectSoundBuffer_SetFormat FFFFFF07
#define HAS_IDirectSoundBuffer_SetFormat 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetOutputBuffer
#define SYM_IDirectSoundBuffer_SetOutputBuffer FFFFFF08
#define HAS_IDirectSoundBuffer_SetOutputBuffer 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetRolloffCurve
#define SYM_IDirectSoundBuffer_SetRolloffCurve FFFFFF09
#define HAS_IDirectSoundBuffer_SetRolloffCurve 0
#endif
#ifndef SYM_IDirectSoundBuffer_StopEx
#define SYM_IDirectSoundBuffer_StopEx FFFFFF0A
#define HAS_IDirectSoundBuffer_StopEx 0
#endif
#ifndef SYM_DirectSoundUseLightHRTF
#define SYM_DirectSoundUseLightHRTF FFFFFF0B
#define HAS_DirectSoundUseLightHRTF 0
#endif
#ifndef SYM_IDirectSoundStream_SetEG
#define SYM_IDirectSoundStream_SetEG FFFFFF0C
#define HAS_IDirectSoundStream_SetEG 0
#endif

#ifndef SYM_IDirectSoundBuffer_PlayEx
#define SYM_IDirectSoundBuffer_PlayEx FFFFFF0D
#define HAS_IDirectSoundBuffer_PlayEx 0
#endif
#ifndef SYM_IDirectSound_GetCaps
#define SYM_IDirectSound_GetCaps FFFFFF0E
#define HAS_IDirectSound_GetCaps 0
#endif
#ifndef SYM_IDirectSound_SetAllParameters
#define SYM_IDirectSound_SetAllParameters FFFFFF0F
#define HAS_IDirectSound_SetAllParameters 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetNotificationPositions
#define SYM_IDirectSoundBuffer_SetNotificationPositions FFFFFF10
#define HAS_IDirectSoundBuffer_SetNotificationPositions 0
#endif
namespace {

constexpr uint32_t kStreamVtable = SYM(DSound_StreamVtable);  // CDirectSoundStream XMediaObject vtable
constexpr uint32_t kStreamVtable2 = SYM(DSound_StreamVtable2);
constexpr uint32_t kPacketPending = 0x8000000A, kFlushed = 0x80004004;  // E_PENDING, E_ABORT

struct Packet {
    uint32_t data, size, completed_ptr, status_ptr, context;
    uint32_t used = 0;
};

struct Voice {
    uint32_t obj = 0;
    bool stream = false;
    int refs = 1;
    // format
    uint16_t tag = 1, channels = 1, bits = 16, align = 2;
    uint32_t rate = 48000;
    // buffer
    // play region in bytes from data, loop region in bytes from the play region
    uint32_t data = 0, bytes = 0, loop_start = 0, loop_len = 0, play_start = 0, play_len = 0;
    uint32_t owned = 0;  // memory the library made for the buffer
    bool playing = false, looping = false, paused = false;
    bool sync = false;  // held until IDirectSound_SynchPlayback
    bool active = false, ending = false;  // stream: took a packet since it went quiet, quiet again once they run out
    uint32_t trace_polls = 0;
    double pos = 0;  // frames
    uint32_t freq = 0;
    // stream
    uint32_t max_packets = 1, callback = 0, context = 0;
    std::deque<Packet> packets;
    // levels
    float volume = 1, headroom = 1;
    uint8_t nbins = 0, bin[8] = {};
    int32_t bin_mb[32] = {};  // by mix bin
    std::vector<float> curve;  // rolloff
    bool is3d = false;
    uint32_t mode = 0;  // DS3DMODE: 1 head relative, 2 disabled
    std::vector<std::pair<uint32_t, uint32_t>> notify;  // (byte offset in the play region, event handle)
    float p[3] = {}, min_dist = 1, max_dist = 1e9f;
    // ADPCM block cache
    int64_t block = -1;
    int16_t decoded[65 * 8];
};

struct Done {
    uint32_t voice, callback, context, packet_context, status;
};

std::recursive_mutex g_lock;
std::map<uint32_t, Voice> g_voices;
float g_listener[3] = {}, g_front[3] = {0, 0, 1}, g_top[3] = {0, 1, 0};
// Mix bin headroom, in 6 dB steps (the APU's 3-bit shift per bin). The library's settings start every
// bin at 1 but the last at 0 (the DirectSound object's constructor in the 5455 library fills them
// before DirectSoundCreate returns); IDirectSound_SetMixBinHeadroom changes one.
uint8_t g_bin_headroom[32] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
// Completed packets' callbacks, run as the XDK runs them: in DirectSoundDoWork on the title's thread, so they never
// overlap the title's own stream code. A stream flushed or released runs its own at once, before it is gone.
std::deque<Done> g_done;
std::condition_variable_any g_done_cv;
thread_local std::vector<Done> t_flushed;  // run by the STREAM call that flushed them, once g_lock is let go
std::atomic<int64_t> g_pumped{0};          // the last DirectSoundDoWork, steady ms
bool g_started = false;
uint32_t g_ds = 0;
// Host-side audio proof counters (see docs/audio.md): what the guest asked for,
// what it queued, and what the mixer consumed.
uint64_t g_stat_buffers = 0, g_stat_streams = 0, g_stat_process = 0, g_stat_process_bytes = 0, g_stat_completed = 0,
         g_stat_getstatus = 0, g_stat_plays = 0, g_stat_renders = 0, g_stat_setdata = 0;
float g_stat_peak = 0.0f;


float Db(int32_t hundredths) { return hundredths <= -10000 ? 0.0f : std::pow(10.0f, hundredths / 2000.0f); }
bool TraceCursor() { static const bool on = XBE_GETENV("XBE_TRACE_DS_CURSOR") != nullptr; return on; }

uint32_t FramesOf(const Voice& v, uint32_t bytes) {
    if (v.tag == 0x69) return bytes / (36u * v.channels) * 64;  // WAVE_FORMAT_XBOX_ADPCM
    return bytes / std::max<uint32_t>(v.align, 1);
}
uint32_t BytesOf(const Voice& v, uint32_t frames) {
    if (v.tag == 0x69) return frames / 64 * 36 * v.channels;
    return frames * v.align;
}

const int kIndex[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};
const int kStep[89] = {7,     8,     9,     10,    11,    12,    13,    14,    16,    17,    19,    21,    23,    25,    28,
                       31,    34,    37,    41,    45,    50,    55,    60,    66,    73,    80,    88,    97,    107,   118,
                       130,   143,   157,   173,   190,   209,   230,   253,   279,   307,   337,   371,   408,   449,   494,
                       544,   598,   658,   724,   796,   876,   963,   1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
                       2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,  5894,  6484,  7132,  7845,  8630,
                       9493,  10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};

// one 36 byte per channel IMA block, the voice plays 64 of its 65 frames
void DecodeBlock(const uint8_t* b, int ch, int16_t* out) {
    for (int c = 0; c < ch; c++) {
        int pred = int16_t(b[c * 4] | b[c * 4 + 1] << 8), idx = std::min<int>(b[c * 4 + 2], 88);
        out[c] = int16_t(pred);
        const uint8_t* d = b + ch * 4;
        for (int k = 0; k < 8; k++)
            for (int j = 0; j < 8; j++) {
                int n = (d[(k * ch + c) * 4 + j / 2] >> ((j & 1) * 4)) & 15;
                int step = kStep[idx], diff = step >> 3;
                if (n & 1) diff += step >> 2;
                if (n & 2) diff += step >> 1;
                if (n & 4) diff += step;
                pred = std::clamp(n & 8 ? pred - diff : pred + diff, -32768, 32767);
                idx = std::clamp(idx + kIndex[n], 0, 88);
                out[(1 + k * 8 + j) * ch + c] = int16_t(pred);
            }
    }
}

// sample of channel c at frame f of memory starting at data
float Sample(Voice& v, uint32_t data, uint32_t f, int c) {
    c = std::min<int>(c, v.channels - 1);
    const uint8_t* p = static_cast<const uint8_t*>(HostPtr(data));
    if (v.tag == 0x69) {
        int64_t at = int64_t(data) + int64_t(f / 64) * 36 * v.channels;
        if (at != v.block) {
            DecodeBlock(static_cast<const uint8_t*>(HostPtr(uint32_t(at))), std::min<int>(v.channels, 8), v.decoded);
            v.block = at;
        }
        return v.decoded[(f % 64) * v.channels + c] / 32768.0f;
    }
    if (v.bits == 8) return (p[f * v.align + c] - 128) / 128.0f;
    int16_t s;
    std::memcpy(&s, p + f * v.align + c * 2, 2);
    return s / 32768.0f;
}

void Complete(Voice& v, Packet& pk, uint32_t status) {
    g_stat_completed++;
    if (pk.completed_ptr) W32(pk.completed_ptr, status == 0 ? pk.size : pk.used);
    if (pk.status_ptr) W32(pk.status_ptr, status);
    if (v.callback) {
        g_done.push_back({v.obj, v.callback, v.context, pk.context, status});
        g_done_cv.notify_one();
    } else if (pk.context) {
        if (ObjectRef e = FromHandle(pk.context)) SetEvent(*e);
    }
}

// gain of voice channel c on host left and right. A hardware voice holds two channels and owns a run of slots,
// which alternate left and right; a buffer of more channels takes a hardware voice per pair, each with the next
// run of slots (a 6-channel buffer on bins 0-5: channels 0-1 on 0 and 1, 2-3 on 2 and 3, 4-5 on 4 and 5).
constexpr uint32_t kMaxChannels = 8;
void Levels(Voice& v, float g[kMaxChannels][2]) {
    static const uint8_t kFront[2] = {0, 1};
    const uint8_t* bin = v.nbins ? v.bin : kFront;
    uint32_t n = v.nbins ? v.nbins : 2, voices = (std::max<uint32_t>(v.channels, 1) - 1) / 2 + 1;
    uint32_t per = std::max<uint32_t>(n / voices, 2), step = v.channels == 1 ? 1 : 2;
    bool speakers = false;
    for (uint32_t s = 0; s < n; s++) speakers |= bin[s] < 10 && bin[s] != 3;
    const uint32_t channels = std::min(std::max<uint32_t>(v.channels, 1), kMaxChannels);
    for (uint32_t c = 0; c < kMaxChannels; c++) {
        g[c][0] = g[c][1] = 0;
        const uint32_t first = c / 2 * per;  // this channel's hardware voice's slots
        for (uint32_t s = first + c % 2; c < channels && s < first + per && s < n; s += step) {
            uint32_t b = bin[s];
            if (speakers && (b == 3 || b > 9)) continue;  // sub and effect sends
            float x = Db(v.bin_mb[b]) * v.volume * v.headroom * Db(-600 * g_bin_headroom[b]);
            if (!speakers) {
                g[c][0] = std::max(g[c][0], x);
                g[c][1] = std::max(g[c][1], x);
                continue;
            }
            // The stereo fold of the speaker bins, measured against xbased (which runs the APU and the
            // title's DSP program) on NCAA Football 2004: L = FL + 0.707 C + 0.707 BL, R likewise. The
            // bins a voice reaches add up. Even bins are left, odd right, 2 is the centre.
            if (b == 2 || b == 4 || b == 5) x *= 0.707f;
            if (b == 2 || !(b & 1)) g[c][0] += x;
            if (b == 2 || (b & 1)) g[c][1] += x;
        }
    }
    if (!v.is3d || v.mode == 2) return;
    bool rel = v.mode == 1;  // the position is already in listener space
    float d[3] = {v.p[0], v.p[1], v.p[2]};
    for (int i = 0; i < 3 && !rel; i++) d[i] -= g_listener[i];
    float dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float att = 1;
    if (dist > v.min_dist && v.curve.empty()) {
        att = v.min_dist / std::min(dist, v.max_dist);
    } else if (dist > v.min_dist && v.max_dist > v.min_dist) {
        // points spread evenly from min to max distance, 1.0 at min
        float at = (std::min(dist, v.max_dist) - v.min_dist) / (v.max_dist - v.min_dist) * v.curve.size();
        size_t i = std::min(size_t(at), v.curve.size() - 1);
        float from = i ? v.curve[i - 1] : 1.0f;
        att = from + (v.curve[i] - from) * (at - i);
    }
    float right[3] = {g_top[1] * g_front[2] - g_top[2] * g_front[1], g_top[2] * g_front[0] - g_top[0] * g_front[2],
                      g_top[0] * g_front[1] - g_top[1] * g_front[0]};
    float side = rel ? d[0] : d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
    float pan = dist > 1e-3f ? side / dist : 0.0f;
    for (uint32_t c = 0; c < kMaxChannels; c++) {
        g[c][0] *= att * std::min(1.0f, 1.0f - pan);
        g[c][1] *= att * std::min(1.0f, 1.0f + pan);
    }
}

// a stream goes quiet: the synch hold ends, a started one loses its pause as well
void Deactivate(Voice& v) {
    v.sync = false;
    if (v.active) v.active = v.paused = v.ending = false;
}

// Diagnostic: pre-mute stereo float32 WAV dump of the mixed output.
// Enable with XBE_DSOUND_DUMP=/path/file.wav (run with XBE_MUTE=1 to silence the host).
static void DumpPcm(const float* out, uint32_t frames) {
    const char* path = XBE_GETENV("XBE_DSOUND_DUMP");
    if (!path || !*path) return;
    struct WavHdr { char riff[4]; uint32_t riffSize; char wave[4]; char fmt[4]; uint32_t fmtSize;
                    uint16_t format; uint16_t ch; uint32_t rate; uint32_t byteRate; uint16_t block;
                    uint16_t bits; char data[4]; uint32_t dataSize; };
    static_assert(sizeof(WavHdr) == 44, "wav header");
    static FILE* f = nullptr;
    static bool tried = false;
    static uint64_t total = 0;
    if (!tried) {
        tried = true;
        f = std::fopen(path, "wb");
        if (f) {
            WavHdr h = {{'R','I','F','F'}, 36, {'W','A','V','E'}, {'f','m','t',' '}, 16, 3, 2, 48000,
                        48000u * 2u * 4u, 8, 32, {'d','a','t','a'}, 0};
            std::fwrite(&h, sizeof h, 1, f);
        }
    }
    if (!f) return;
    std::fwrite(out, sizeof(float), size_t(frames) * 2u, f);
    total += frames;
    if (total % 48000u < frames) {
        uint32_t dataSize = uint32_t(total * 8u);
        uint32_t riffSize = 36u + dataSize;
        std::fseek(f, 4, SEEK_SET); std::fwrite(&riffSize, 4, 1, f);
        std::fseek(f, 40, SEEK_SET); std::fwrite(&dataSize, 4, 1, f);
        std::fseek(f, 0, SEEK_END); std::fflush(f);
    }
}
// Diagnostic: XBE_DSOUND_DUMP_VOICES=dir writes each voice's first channel before its levels, raw
// float32 mono at the output rate, one file per voice (v<obj>.f32), all in step with XBE_DSOUND_DUMP,
// so a reference recording can be fitted against the title's own voices.
static const bool g_vdump_on = std::getenv("XBE_DSOUND_DUMP_VOICES") != nullptr;
static std::map<uint32_t, std::vector<float>> g_vdump;
static uint64_t g_vdump_total = 0;
static void DumpVoices(uint32_t frames) {
    if (!g_vdump_on) return;
    static const char* dir = XBE_GETENV("XBE_DSOUND_DUMP_VOICES");
    static std::map<uint32_t, FILE*> files;
    for (auto& [obj, buf] : g_vdump) {
        FILE*& f = files[obj];
        if (!f) {
            char path[512]; std::snprintf(path, sizeof path, "%s/v%08X.f32", dir, obj);
            f = std::fopen(path, "wb");
            std::vector<float> z(4800, 0.0f);
            for (uint64_t n = g_vdump_total; n > 0;) { size_t k = size_t(std::min<uint64_t>(n, z.size())); std::fwrite(z.data(), 4, k, f); n -= k; }
        }
        buf.resize(frames, 0.0f);
        std::fwrite(buf.data(), 4, frames, f);
        if ((g_vdump_total + frames) % audio::kRate < frames) std::fflush(f);
        std::fill(buf.begin(), buf.end(), 0.0f);
    }
    for (auto& [obj, f] : files) if (!g_vdump.count(obj)) { std::vector<float> z(frames, 0.0f); std::fwrite(z.data(), 4, frames, f); }
    g_vdump_total += frames;
}
void Render(float* out, uint32_t frames) {
    std::memset(out, 0, frames * 2 * sizeof(float));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    for (auto& [obj, v] : g_voices) {
        if (v.paused || v.sync || (!v.stream && !v.playing)) continue;
        float g[kMaxChannels][2];
        Levels(v, g);
        const int nch = int(std::min(std::max<uint32_t>(v.channels, 1), kMaxChannels));
        uint32_t base = v.data + v.play_start;
        uint32_t notify_before = BytesOf(v, uint32_t(v.pos));
        double step = double(v.freq ? v.freq : v.rate) / audio::kRate;
        for (uint32_t i = 0; i < frames; i++) {
            uint32_t f = uint32_t(v.pos);
            float x[kMaxChannels], x1[kMaxChannels];  // this frame and the next, interpolated between
            if (v.stream) {
                while (!v.packets.empty() && f >= FramesOf(v, v.packets.front().size)) {
                    Packet pk = v.packets.front();
                    v.packets.pop_front();
                    pk.used = pk.size;
                    Complete(v, pk, 0);
                    v.pos -= FramesOf(v, pk.size);
                    f = uint32_t(v.pos);
                }
                if (v.packets.empty()) {
                    v.pos = 0;
                    if (v.ending) Deactivate(v);
                    break;
                }
                Packet& pk = v.packets.front();
                for (int c = 0; c < nch; c++) x[c] = Sample(v, pk.data, f, c);
                if (f + 1 < FramesOf(v, pk.size)) {
                    for (int c = 0; c < nch; c++) x1[c] = Sample(v, pk.data, f + 1, c);
                } else if (v.packets.size() > 1) {
                    for (int c = 0; c < nch; c++) x1[c] = Sample(v, v.packets[1].data, 0, c);
                } else {
                    for (int c = 0; c < nch; c++) x1[c] = x[c];
                }
            } else {
                uint32_t start = v.looping ? FramesOf(v, v.loop_start) : 0;
                uint32_t end = FramesOf(v, v.looping ? v.loop_start + v.loop_len : v.play_len);
                if (f >= end) {
                    if (!v.looping || end <= start) {
                        v.playing = false;
                        v.pos = 0;
                        break;
                    }
                    v.pos = start + std::fmod(v.pos - start, double(end - start));
                    f = uint32_t(v.pos);
                }
                if (!v.data) break;
                for (int c = 0; c < nch; c++) x[c] = Sample(v, base, f, c);
                uint32_t next = f + 1 < end ? f + 1 : v.looping ? start : f;
                for (int c = 0; c < nch; c++) x1[c] = Sample(v, base, next, c);
            }
            float t = float(v.pos - f);
            float l = 0, r = 0;
            for (int c = 0; c < nch; c++) {
                float y = x[c] + (x1[c] - x[c]) * t;
                l += y * g[c][0];
                r += y * g[c][1];
                if (c == 0) x[0] = y;
            }
            if (g_vdump_on) {
                auto& vb = g_vdump[v.obj];
                vb.resize(frames, 0.0f);
                vb[i] = x[0];
            }
            out[i * 2] += l;
            out[i * 2 + 1] += r;
            v.pos += step;
        }
        // buffer notifications: the play cursor passed the offset, so the event is set
        if (!v.stream && v.playing && !v.notify.empty()) {
            uint32_t after = BytesOf(v, uint32_t(v.pos));
            for (auto& [off, ev] : v.notify) {
                if (off == 0xFFFFFFFFu || !ev) continue;  // DSBPN_OFFSETSTOP is not reproduced
                bool crossed = after >= notify_before ? (off > notify_before && off <= after)
                                                       : (off > notify_before || off <= after);
                if (crossed) {
                    if (ObjectRef e = FromHandle(ev)) SetEvent(*e);
                }
            }
        }
    }
    DumpPcm(out, frames);
    DumpVoices(frames);
    for (uint32_t i = 0; i < frames * 2; i++) out[i] = std::clamp(out[i], -1.0f, 1.0f);
    // Mixer-side proof: peak of what was just mixed, plus a throttled census.
    for (uint32_t i = 0; i < frames * 2; i++) g_stat_peak = std::max(g_stat_peak, std::fabs(out[i]));
    // XBE_TRACE_DSOUND=1: a census of the mixer every 500 renders (voices, queued data, peak level)
    static const bool census = XBE_GETENV("XBE_TRACE_DSOUND") != nullptr;
    if (++g_stat_renders % 500 == 0 && census) {
        uint32_t live = 0, playing = 0, queued_pk = 0;
        uint64_t queued_bytes = 0;
        for (auto& [obj, v] : g_voices) {
            live++;
            if (v.stream ? !v.packets.empty() : v.playing) playing++;
            queued_pk += uint32_t(v.packets.size());
            for (auto& pk : v.packets) queued_bytes += pk.size;
        }
        LOGI("dsound: mix renders=%llu voices=%u sounding=%u queued_pk=%u queued_bytes=%llu process=%llu "
             "process_bytes=%llu completed=%llu plays=%llu setdata=%llu getstatus=%llu peak=%.4f",
             (unsigned long long)g_stat_renders, live, playing, queued_pk, (unsigned long long)queued_bytes,
             (unsigned long long)g_stat_process, (unsigned long long)g_stat_process_bytes,
             (unsigned long long)g_stat_completed, (unsigned long long)g_stat_plays,
             (unsigned long long)g_stat_setdata, (unsigned long long)g_stat_getstatus, g_stat_peak);
        g_stat_peak = 0.0f;
        // XBE_TRACE_DSOUND_VOICES=1: one line per sounding voice with each census, to tell a voice
        // that stops getting data from one that plays at no level.
        static const bool voices = XBE_GETENV("XBE_TRACE_DSOUND_VOICES") != nullptr;
        if (voices) {
            for (auto& [obj, v] : g_voices) {
                if (!(v.stream ? !v.packets.empty() : v.playing)) continue;
                char bins[160] = {}; size_t off = 0;
                for (uint32_t i = 0; i < v.nbins && i < 8 && off + 16 < sizeof bins; i++)
                    off += size_t(std::snprintf(bins + off, sizeof bins - off, "%s%u:%d", i ? "," : "",
                                                v.bin[i], int(v.bin_mb[v.bin[i]])));
                LOGI("dsound: voice obj=%08X %s tag=%u ch=%u rate=%u freq=%u vol=%.3f headroom=%.3f 3d=%d "
                     "loop=%d paused=%d packets=%u pos=%.0f bins=%s",
                     obj, v.stream ? "stream" : "buffer", v.tag, v.channels, v.rate, v.freq, v.volume,
                     v.headroom, int(v.is3d), int(v.looping), int(v.paused), uint32_t(v.packets.size()),
                     v.pos, bins);
            }
        }
    }
}

int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void Run(X86Context& ctx, const std::vector<Done>& done) {
    for (const Done& d : done) CallGuest(ctx, d.callback, {d.context, d.packet_context, d.status});
}

// The voices are read at the console's pace, not the host device's. A device pulls in periods (10 ms
// chunks, several at once: a 2048-frame PipeWire period is 43 ms), and mixing straight from that pull
// read the title's buffers a whole period ahead of real time. NCAA Football 2004 plays its 5.1 output
// through 2400-frame (50 ms) PCM rings that it refills by the play cursor, so the mixer overtook the
// refill and played the previous lap of the ring for ~220 frames every ~160 ms (clicks). Here a mixer
// thread renders 1 ms at a time by the wall clock into a FIFO, and the device drains the FIFO behind
// it. That lag starts at 20 ms and grows by any shortfall a pull finds, so it settles just above the
// device's period. The mixer's pace follows the device's clock (see Mix).
namespace paced {
constexpr uint32_t kCap = 1u << 15;  // frames (683 ms)
std::mutex g_fifo_lock;
std::vector<float> g_fifo(kCap * 2);
uint64_t g_head = 0, g_tail = 0;  // frames written, frames read
uint32_t g_lead = audio::kRate / 50;  // frames the device lags the mixer by
bool g_priming = true;
uint32_t g_pull = 0;  // the device's largest burst of pulls

// the device side: it lags the mixer by the lead, and an underrun grows the lead and waits for it again
void Pull(float* out, uint32_t frames) {
    std::lock_guard<std::mutex> lock(g_fifo_lock);
    const uint64_t have = g_head - g_tail;
    {
        // a device pull is often several callbacks back to back: size the burst, not the call
        static std::chrono::steady_clock::time_point prev;
        static uint32_t burst = 0;
        const auto now = std::chrono::steady_clock::now();
        burst = now - prev < std::chrono::milliseconds(2) ? burst + frames : frames;
        prev = now;
        g_pull = std::max(g_pull, burst);
    }
    if (g_priming && have >= uint64_t(g_lead) + frames) g_priming = false;
    if (!g_priming && have < frames) {
        const uint32_t grown = std::min<uint32_t>(g_lead + uint32_t(frames - have) + audio::kRate / 200, kCap / 2);
        LOGI("dsound: output underrun, lead %u -> %u frames (device pulled %u, %llu ready)", g_lead, grown, frames,
             (unsigned long long)have);
        g_lead = grown;
        g_priming = true;
    }
    if (g_priming) {
        std::memset(out, 0, frames * 2 * sizeof(float));
        return;
    }
    for (uint32_t i = 0; i < frames; i++) {
        const float* f = &g_fifo[((g_tail + i) % kCap) * 2];
        out[i * 2] = f[0];
        out[i * 2 + 1] = f[1];
    }
    g_tail += frames;
    // far behind (the mixer ran while nothing pulled): catch up to the lead
    if (g_head - g_tail > uint64_t(g_lead) + g_pull + audio::kRate / 10) g_tail = g_head - g_lead - g_pull;
}

// The console side: the voices are read 1 ms at a time on the wall clock, never in bursts. The
// device's clock is not the host's (SDL's dummy device drains ~1.2% fast), so the pace leans up to 2.5%
// towards keeping the FIFO at the lead plus one device pull, the way an APU's clock would be the
// output's.
[[noreturn]] void Mix() {
    using namespace std::chrono;
    constexpr uint32_t kStep = audio::kRate / 1000;
    float buf[kStep * 2];
    auto last = steady_clock::now();
    double due = 0;   // frames owed by the clock
    double level_avg = 0;
    for (;;) {
        const auto now = steady_clock::now();
        const double dt = duration<double>(now - last).count();
        last = now;
        double target, level;
        {
            std::lock_guard<std::mutex> lock(g_fifo_lock);
            level = double(g_head - g_tail);
            target = double(g_lead) + double(g_pull);
        }
        level_avg += (level - level_avg) * std::min(1.0, dt / 0.5);  // ~0.5 s average
        const double adj = std::clamp((target - level_avg) / double(audio::kRate), -0.025, 0.025);
        due += std::min(dt, 1.0) * audio::kRate * (1.0 + adj);  // a long stall: skip, not race
        while (due >= kStep) {
            Render(buf, kStep);
            due -= kStep;
            std::lock_guard<std::mutex> lock(g_fifo_lock);
            if (g_head - g_tail + kStep > kCap) g_tail = g_head + kStep - kCap;  // nobody pulling: drop the oldest
            for (uint32_t i = 0; i < kStep; i++) {
                float* f = &g_fifo[((g_head + i) % kCap) * 2];
                f[0] = buf[i * 2];
                f[1] = buf[i * 2 + 1];
            }
            g_head += kStep;
        }
        std::this_thread::sleep_for(microseconds(500));
    }
}
}  // namespace paced

void Start() {
    if (g_started) return;
    g_started = true;
    audio::StartOutput(paced::Pull);
    std::thread(paced::Mix).detach();
    // for a title that never calls DirectSoundDoWork: its callbacks come from here instead
    StartHostThread("dsound", [](X86Context& ctx) {
        constexpr int64_t kPumpMs = 250;
        for (;;) {
            std::vector<Done> done;
            {
                std::unique_lock<std::recursive_mutex> lock(g_lock);
                g_done_cv.wait_for(lock, std::chrono::milliseconds(50));
                if (NowMs() - g_pumped < kPumpMs) continue;
                done.assign(g_done.begin(), g_done.end());
                g_done.clear();
            }
            Run(ctx, done);
        }
    });
}

// WAVEFORMATEX
void ReadFormat(Voice& v, uint32_t wfx) {
    if (!wfx) return;
    v.tag = R16(wfx);
    v.channels = std::max<uint16_t>(R16(wfx + 2), 1);
    v.rate = R32(wfx + 4);
    v.align = std::max<uint16_t>(R16(wfx + 12), 1);
    v.bits = R16(wfx + 14);
    if (v.tag != 1 && v.tag != 0x69) LOG_FIRST(8, "dsound: format tag %X not supported", v.tag);
    LOG_FIRST(64, "dsound: format tag=%X ch=%u rate=%u align=%u bits=%u", v.tag, v.channels, v.rate, v.align, v.bits);
}

// DSMIXBINS: the voice's bins and their volumes
void SetBins(Voice& v, uint32_t mixbins) {
    v.nbins = 0;  // none listed: front left and right
    if (!mixbins) return;
    uint32_t n = std::min<uint32_t>(R32(mixbins), 8), pairs = R32(mixbins + 4);
    for (uint32_t i = 0; i < n; i++) {
        v.bin[i] = R32(pairs + i * 8) & 31;
        v.bin_mb[v.bin[i]] = int32_t(R32(pairs + i * 8 + 4));
    }
    v.nbins = uint8_t(n);
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) {
        static uint32_t logged = 0;
        if (logged++ < 32) {
            char buf[256] = {}; size_t off = 0;
            for (uint32_t i = 0; i < n && i < 8 && off + 24 < sizeof buf; i++)
                off += size_t(std::snprintf(buf + off, sizeof buf - off, "%s%u:%d", i ? "," : "",
                                            v.bin[i], int(v.bin_mb[v.bin[i]])));
            LOGI("DSMIX SetBins n=%u [%s]", n, buf);
        }
    }
}
// volumes only, the bins stay
void SetBinVolumes(Voice& v, uint32_t mixbins) {
    if (!mixbins) return;
    uint32_t n = std::min<uint32_t>(R32(mixbins), 32), pairs = R32(mixbins + 4);
    for (uint32_t i = 0; i < n; i++) v.bin_mb[R32(pairs + i * 8) & 31] = int32_t(R32(pairs + i * 8 + 4));
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) {
        static uint32_t logged = 0;
        if (logged++ < 16) {
            char buf[256] = {}; size_t off = 0;
            for (uint32_t i = 0; i < n && i < 8 && off + 24 < sizeof buf; i++)
                off += size_t(std::snprintf(buf + off, sizeof buf - off, "%s%u:%d", i ? "," : "",
                                            R32(pairs + i * 8) & 31, int(int32_t(R32(pairs + i * 8 + 4)))));
            LOGI("DSMIX SetBinVolumes n=%u [%s]", n, buf);
        }
    }
}
// 600 mB unless 3D or a mix in or effect in buffer
float DefaultHeadroom(uint32_t flags) { return flags & 0x382010 ? 1.0f : Db(-600); }

Voice* Find(uint32_t obj) {
    auto it = g_voices.find(obj);
    return it == g_voices.end() ? nullptr : &it->second;
}

uint32_t NewBuffer(uint32_t desc, uint32_t out) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Start();
    uint32_t obj = mem::AllocSystem(0x40);
    std::memset(HostPtr(obj), 0, 0x40);
    Voice& v = g_voices[obj];
    v.obj = obj;
    uint32_t flags = R32(desc + 4), bytes = R32(desc + 8);  // DSBUFFERDESC: size, flags, bytes, format, mix bins
    ReadFormat(v, R32(desc + 12));
    if (TraceCursor() && !v.rate)
        LOGI("dsound: zero-rate create obj=%08X format=%08X tag=%X channels=%u align=%u bits=%u",
             obj, R32(desc + 12), v.tag, v.channels, v.align, v.bits);
    SetBins(v, R32(desc + 16));
    v.is3d = flags & 0x10;  // DSBCAPS_CTRL3D
    v.headroom = DefaultHeadroom(flags);
    if (bytes) {
        v.data = v.owned = mem::AllocContiguous(bytes, 0, 0xFFFFFFFF, 4);
        v.bytes = v.play_len = v.loop_len = bytes;
    }
    g_stat_buffers++;
    LOG_FIRST(48, "dsound: buffer #%llu obj=%08X tag=%X ch=%u rate=%u bits=%u bytes=%u flags=%08X bins=%u", (unsigned long long)g_stat_buffers, obj, v.tag, v.channels, v.rate, v.bits, bytes, flags, v.nbins);
    W32(out, obj);
    return 0;
}

float F32(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

}  // namespace

// device

// DSOUND objects are the host's; .XTLID names linked exports that would still run console code on them
static void AuditExports() {
    static const uint32_t handled[] = {
        SYM(DirectSoundCreate), SYM(IDirectSound_Release), SYM(DirectSoundUseFullHRTF), SYM(DirectSoundUseLightHRTF),
        SYM(IDirectSound_GetSpeakerConfig), SYM(IDirectSound_GetCaps), SYM(IDirectSound_SetAllParameters),
        SYM(IDirectSoundBuffer_SetNotificationPositions),
        SYM(IDirectSound_SetEffectData), SYM(IDirectSound_EnableHeadphones), SYM(IDirectSound_SetMixBinHeadroom),
        SYM(IDirectSound_CommitDeferredSettings), SYM(IDirectSound_SetDopplerFactor), SYM(IDirectSound_SetRolloffFactor),
        SYM(IDirectSound_SetDistanceFactor), SYM(IDirectSound_SetVelocity), SYM(IDirectSound_SetI3DL2Listener),
        SYM(IDirectSound_SetPosition), SYM(IDirectSound_SetOrientation), SYM(IDirectSound_SynchPlayback), SYM(DirectSoundDoWork),
        SYM(IDirectSound_DownloadEffectsImage), SYM(IDirectSound_GetEffectData), SYM(IDirectSound_CommitEffectData),
        SYM(IDirectSound_GetOutputLevels), SYM(IDirectSoundBuffer_SetPlayRegion), SYM(IDirectSoundBuffer_SetAllParameters),
        SYM(IDirectSoundBuffer_SetFormat), SYM(IDirectSoundBuffer_SetOutputBuffer), SYM(IDirectSoundBuffer_SetRolloffCurve),
        SYM(IDirectSoundBuffer_StopEx),
        SYM(XAudioDownloadEffectsImage), SYM(DirectSoundCreateBuffer), SYM(IDirectSound_CreateSoundBuffer),
        SYM(IDirectSoundBuffer_Release), SYM(IDirectSoundBuffer_Unlock), SYM(IDirectSoundBuffer_SetBufferData),
        SYM(IDirectSoundBuffer_Play), SYM(IDirectSoundBuffer_PlayEx), SYM(IDirectSoundBuffer_Stop), SYM(IDirectSoundBuffer_Pause), SYM(IDirectSoundBuffer_SetLoopRegion),
        SYM(IDirectSoundBuffer_GetStatus), SYM(IDirectSoundBuffer_GetCurrentPosition), SYM(IDirectSoundBuffer_SetCurrentPosition),
        SYM(IDirectSoundBuffer_Lock), SYM(IDirectSoundBuffer_SetVolume), SYM(IDirectSoundBuffer_SetFrequency),
        SYM(IDirectSoundBuffer_SetFilter), SYM(IDirectSoundBuffer_SetHeadroom), SYM(IDirectSoundBuffer_SetMixBinVolumes),
        SYM(IDirectSoundBuffer_SetMixBins), SYM(IDirectSoundBuffer_SetMaxDistance), SYM(IDirectSoundBuffer_SetMinDistance),
        SYM(IDirectSoundBuffer_SetPosition), SYM(IDirectSoundBuffer_SetVelocity), SYM(IDirectSoundBuffer_SetI3DL2Source),
        SYM(DirectSoundCreateStream), SYM(CDirectSoundStream_AddRef), SYM(CDirectSoundStream_SetFormat),
        SYM(CDirectSoundStream_Release), SYM(CDirectSoundStream_GetInfo), SYM(CDirectSoundStream_GetStatus),
        SYM(CDirectSoundStream_Process), SYM(CDirectSoundStream_Discontinuity), SYM(CDirectSoundStream_Flush),
        SYM(CDirectSoundStream_FlushEx), SYM(CDirectSoundStream_Pause), SYM(CDirectSoundStream_SetVolume),
        SYM(CDirectSoundStream_SetFrequency), SYM(CDirectSoundStream_SetFilter), SYM(CDirectSoundStream_SetHeadroom),
        SYM(CDirectSoundStream_SetMixBinVolumes), SYM(CDirectSoundStream_SetMixBins), SYM(CDirectSoundStream_SetMaxDistance),
        SYM(CDirectSoundStream_SetMinDistance), SYM(CDirectSoundStream_SetPosition), SYM(CDirectSoundStream_SetVelocity),
        SYM(CDirectSoundStream_SetI3DL2Source), SYM(IDirectSoundStream_SetEG)};
    std::string left;
    // the library's own section: the WMA decoder shares the export ids and touches no DSOUND object
    uint32_t lo = 0, hi = 0;
    for (auto& s : g_image->sections)
        if (SYM(DirectSoundCreate) - s.va < s.vsize) lo = s.va, hi = s.va + s.vsize;
    for (auto& s : g_image->sections)
        for (uint32_t o = 0; s.name == ".XTLID" && o + 8 <= std::min(s.vsize, s.rsize); o += 8) {
            uint32_t id = g_image->U32(s.raw + o), va = g_image->U32(s.raw + o + 4);
            auto done = [&](uint32_t f) { return std::find(std::begin(handled), std::end(handled), f) != std::end(handled); };
            // a jmp to a host version is covered by it
            if (id >> 16 != 0xB || va < lo || va >= hi || !dispatch::Find(va) || done(va) ||  // 0xB: DSOUND's library id
                (G<uint8_t>(va) == 0xE9 && done(va + 5 + R32(va + 1))))
                continue;
            char b[24];
            std::snprintf(b, sizeof b, " %05X at %08X", id, va);
            left += b;
        }
    if (!left.empty()) LOGW("dsound: exports running their original code:%s", left.c_str());
}

HLE_STDCALL(DirectSoundCreate, 3) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Start();
    if (!g_ds) {
        AuditExports();
        g_ds = mem::AllocSystem(0x40);
        std::memset(HostPtr(g_ds), 0, 0x40);
    }
    W32(a[1], g_ds);
    return 0;
}
HLE_STDCALL(IDirectSound_Release, 1) { return 0; }
HLE_STDCALL(DirectSoundUseFullHRTF, 0) { return 0; }
HLE_STDCALL(DirectSoundUseLightHRTF, 0) { return 0; }
HLE_STDCALL(IDirectSound_GetSpeakerConfig, 2) {
    W32(a[1], 0);  // DSSPEAKER_STEREO
    return 0;
}
// (this, DSCAPS out): four dwords, no dwSize. The 3925 body overwrites the first dword with the free
// 2D voice count; the title passes an uninitialised 16-byte buffer and only logs the values. The
// counts are the MCPX ones the guest APU starts with (192 2D and 64 3D voices); the SGE count has
// no writer in this image and the host keeps no allocation counter, so both read as zero.
HLE_STDCALL(IDirectSound_GetCaps, 2) {
    if (a[1]) {
        W32(a[1], 192);
        W32(a[1] + 4, 64);
        W32(a[1] + 8, 0);
        W32(a[1] + 12, 0);
    }
    return 0;
}
HLE_STDCALL(IDirectSound_SetEffectData, 6) { return 0; }
HLE_STDCALL(IDirectSound_EnableHeadphones, 2) { return 0; }
// (this, mix bin, headroom 0-7)
HLE_STDCALL(IDirectSound_SetMixBinHeadroom, 3) {
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) LOGI("DSMIX MixBinHeadroom bin=%u headroom=%u", a[1], a[2]);
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (a[1] < 32) g_bin_headroom[a[1]] = uint8_t(a[2] & 7);
    return 0;
}
HLE_STDCALL(IDirectSound_CommitDeferredSettings, 1) { return 0; }
HLE_STDCALL(IDirectSound_SetDopplerFactor, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetRolloffFactor, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetDistanceFactor, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetVelocity, 5) { return 0; }
HLE_STDCALL(IDirectSound_SetI3DL2Listener, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetPosition, 5) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    for (int i = 0; i < 3; i++) g_listener[i] = F32(a[1 + i]);
    return 0;
}
HLE_STDCALL(IDirectSound_SetOrientation, 8) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    for (int i = 0; i < 3; i++) {
        g_front[i] = F32(a[1 + i]);
        g_top[i] = F32(a[4 + i]);
    }
    return 0;
}
// (this, DS3DLISTENER, apply): position at +4, orientation front at +0x1C and top at +0x28. The
// factors at +0x34..+0x3C are kept nowhere, as in the single setters; velocity is likewise unused.
HLE_STDCALL(IDirectSound_SetAllParameters, 3) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (a[1]) {
        for (int i = 0; i < 3; i++) {
            g_listener[i] = F32(R32(a[1] + 4 + i * 4));
            g_front[i] = F32(R32(a[1] + 0x1C + i * 4));
            g_top[i] = F32(R32(a[1] + 0x28 + i * 4));
        }
    }
    return 0;
}
HLE_STDCALL(DirectSoundDoWork, 0) {
    g_pumped = NowMs();
    std::vector<Done> done;
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        done.assign(g_done.begin(), g_done.end());
        g_done.clear();
    }
    Run(ctx, done);
    return 0;
}
// starts together every voice played or unpaused with the synch playback flag
HLE_STDCALL(IDirectSound_SynchPlayback, 1) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    for (auto& [obj, v] : g_voices) v.sync = false;
    return 0;
}

// Effects run on the console's DSP and are not reproduced.
// the descriptor keeps the image's effect list so the title finds its indices, every segment points at zeroed memory
static uint32_t EffectsDesc(const std::vector<uint8_t>& img, const char* name) {
    XDK_REQUIRE("dsound", XDK_KEY(EffectsImage_Skip0), XDK_KEY(EffectsImage_Skip1), XDK_KEY(EffectsImage_Desc));
    auto u32 = [&](size_t o) { uint32_t v = 0; if (o + 4 <= img.size()) std::memcpy(&v, &img[o], 4); return v; };
    size_t t = XDK_EffectsImage_Desc + size_t(u32(XDK_EffectsImage_Skip0) + u32(XDK_EffectsImage_Skip1)) * 4;
    uint32_t count = std::min<uint32_t>(u32(t), 64);
    LOGI("dsound: effects image %s, %u effects", name, count);
    uint32_t desc = mem::AllocSystem(8 + std::max(count, 1u) * 32);
    W32(desc, count);
    W32(desc + 4, u32(t + 4));
    for (uint32_t i = 0; i < count; i++) {
        size_t m = t + 8 + i * 32;
        uint32_t d = desc + 8 + i * 32;
        for (int k = 0; k < 4; k++) {
            uint32_t size = u32(m + k * 8 + 4);
            uint32_t seg = mem::AllocSystem(std::max(size, 0x40u));
            std::memset(HostPtr(seg), 0, std::max(size, 0x40u));
            W32(d + k * 8, seg);
            W32(d + k * 8 + 4, size);
        }
    }
    return desc;
}

HLE_STDCALL(XAudioDownloadEffectsImage, 4) {
    std::string name = ReadCString(a[0]);
    std::vector<uint8_t> img;
    if (a[2] & 1) {
        for (auto& sec : g_image->sections)
            if (sec.name == name) img.assign(static_cast<uint8_t*>(HostPtr(sec.va)), static_cast<uint8_t*>(HostPtr(sec.va)) + sec.vsize);
    } else {
        ReadGameFile(name, img);
    }
    uint32_t desc = EffectsDesc(img, name.c_str());
    if (a[3]) W32(a[3], desc);
    return 0;
}

// (this, image, size, location, descriptor out): the title loaded the image itself
HLE_STDCALL(IDirectSound_DownloadEffectsImage, 5) {
    std::vector<uint8_t> img(static_cast<uint8_t*>(HostPtr(a[1])), static_cast<uint8_t*>(HostPtr(a[1])) + a[2]);
    uint32_t desc = EffectsDesc(img, "from memory");
    if (a[4]) W32(a[4], desc);
    return 0;
}
// (this, effect, offset, data, size): SetEffectData keeps nothing, so effect memory reads as zero
HLE_STDCALL(IDirectSound_GetEffectData, 5) {
    if (a[3]) std::memset(HostPtr(a[3]), 0, a[4]);
    return 0;
}
HLE_STDCALL(IDirectSound_CommitEffectData, 1) { return 0; }
// (this, DSOUTPUTLEVELS out, reset peaks): 16 dwords of meters, silent
HLE_STDCALL(IDirectSound_GetOutputLevels, 3) {
    if (a[1]) std::memset(HostPtr(a[1]), 0, 64);
    return 0;
}

// buffers

HLE_STDCALL(DirectSoundCreateBuffer, 2) { return NewBuffer(a[0], a[1]); }
HLE_STDCALL(IDirectSound_CreateSoundBuffer, 4) { return NewBuffer(a[1], a[2]); }

// XBE_TRACE_DSOUND_MIX: what a voice sounds like when it starts
void TracePlay(Voice& v, uint32_t flags) {
    float g[kMaxChannels][2];
    Levels(v, g);
    char buf[160] = {}; size_t off = 0;
    for (uint32_t i = 0; i < v.nbins && off + 16 < sizeof buf; i++)
        off += size_t(std::snprintf(buf + off, sizeof buf - off, "%s%u:%d", i ? "," : "", v.bin[i], int(v.bin_mb[v.bin[i]])));
    LOGI("DSMIX play obj=%08X flags=%X ch=%u tag=%X rate=%u freq=%u len=%u vol=%.3f head=%.3f bins=[%s] first channel L=%.3f R=%.3f",
         v.obj, flags, v.channels, v.tag, v.rate, v.freq, v.play_len, v.volume, v.headroom, buf, g[0][0], g[0][1]);
}
#define BUFFER(name, nargs)                                 \
    static uint32_t buf_##name(Voice& v, const Args& a);    \
    HLE_STDCALL(IDirectSoundBuffer_##name, nargs) {         \
        std::lock_guard<std::recursive_mutex> lock(g_lock); \
        Voice* v = Find(a[0]);                              \
        return v ? buf_##name(*v, a) : 0x80004005u;         \
    }                                                       \
    static uint32_t buf_##name([[maybe_unused]] Voice& v, [[maybe_unused]] const Args& a)

BUFFER(Release, 1) {
    if (--v.refs > 0) return uint32_t(v.refs);
    if (v.owned) mem::FreeContiguous(v.owned);
    uint32_t obj = v.obj;
    g_voices.erase(obj);
    mem::FreeSystem(obj);
    return 0;
}
BUFFER(Unlock, 5) { return 0; }
BUFFER(SetBufferData, 3) {
    g_stat_setdata++;
    if (a[1] == v.data && a[2] == v.bytes) return 0;
    // the library frees its own memory, and makes it again for a size with no data
    if (v.owned && v.owned != a[1]) {
        mem::FreeContiguous(v.owned);
        v.owned = 0;
    }
    v.data = a[1];
    if (!a[1] && a[2]) v.data = v.owned = mem::AllocContiguous(a[2], 0, 0xFFFFFFFF, 4);
    v.bytes = v.play_len = v.loop_len = a[2];
    v.play_start = v.loop_start = 0;
    v.pos = 0;
    v.block = -1;
    return 0;
}
BUFFER(Play, 4) {
    g_stat_plays++;
    v.playing = true;
    v.looping = a[3] & 1;
    if (a[3] & 2) v.pos = 0;
    v.sync = a[3] & 4;
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) TracePlay(v, a[3]);
    if (TraceCursor() && v.play_len <= 2048)
        LOGI("dsound: short play obj=%08X flags=%X len=%u loop=%u/%u tag=%X ch=%u rate=%u align=%u bits=%u freq=%u",
             v.obj, a[3], v.play_len, v.loop_start, v.loop_len, v.tag, v.channels, v.rate, v.align, v.bits, v.freq);
    return 0;
}
// (this, reference time low, reference time high, flags): Play with a scheduled
// start time. The game passes time 0 (play now); a future time plays now too,
// the scheduling offset is not reproduced. Flags share Play's low bits.
BUFFER(PlayEx, 4) {
    g_stat_plays++;
    v.playing = true;
    v.looping = a[3] & 1;
    if (a[3] & 2) v.pos = 0;
    v.sync = a[3] & 4;
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) TracePlay(v, a[3]);
    return 0;
}
BUFFER(Stop, 1) {
    v.playing = false;
    return 0;
}
// (this, time low, time high, flags): stops now, the release envelope is not reproduced
BUFFER(StopEx, 4) {
    v.playing = false;
    return 0;
}
// (this, mode): 1 pauses, 2 pauses until IDirectSound_SynchPlayback, 0 resumes.
// Wired from the guest's xtlid 0xB0057 entry, whose original code forwards the
// mode to the buffer's inner object; on a host buffer object that inner
// pointer is null and the guest code faults reading it.
BUFFER(Pause, 2) {
    v.paused = a[1] == 1;
    v.sync = a[1] == 2;
    return 0;
}
// (this, start, length) in bytes, 0 length plays to the end. The loop becomes the whole region.
BUFFER(SetPlayRegion, 3) {
    if (a[1] > v.bytes || a[2] > v.bytes - a[1]) return 0x88780032u;  // DSERR_INVALIDCALL
    v.play_start = a[1];
    v.play_len = v.loop_len = a[2] ? a[2] : v.bytes - a[1];
    v.loop_start = 0;
    v.pos = 0;
    v.block = -1;
    return 0;
}
BUFFER(SetLoopRegion, 3) {
    if (a[1] > v.play_len || a[2] > v.play_len - a[1]) return 0x88780032u;
    v.loop_start = a[1];
    v.loop_len = a[2] ? a[2] : v.play_len - a[1];
    return 0;
}
// (this, count, DSBPOSITIONNOTIFY[]): 8-byte entries of (offset, event). The mixer sets each
// event as the play cursor passes its offset; see Render.
BUFFER(SetNotificationPositions, 3) {
    v.notify.clear();
    for (uint32_t i = 0; a[2] && i < std::min<uint32_t>(a[1], 64); i++)
        v.notify.emplace_back(R32(a[2] + i * 8), R32(a[2] + i * 8 + 4));
    return 0;
}
BUFFER(GetStatus, 2) {
    W32(a[1], (v.playing ? 1u : 0u) | (v.playing && v.looping ? 4u : 0u));  // DSBSTATUS_PLAYING, DSBSTATUS_LOOPING
    return 0;
}
BUFFER(GetCurrentPosition, 3) {
    uint32_t p = BytesOf(v, uint32_t(v.pos));
    // Optional, bounded tracing for short ring buffers, sampled under g_lock.
    if (TraceCursor() && v.play_len <= 2048) {
        const uint32_t n = ++v.trace_polls;
        if (n <= 4 || n % 300 == 0)
            LOGI("dsound: cursor obj=%08X calls=%u playing=%u looping=%u paused=%u sync=%u "
                 "data=%08X bytes=%u play_len=%u loop=%u/%u tag=%X channels=%u rate=%u align=%u bits=%u freq=%u pos=%.2f p=%u",
                 v.obj, n, v.playing, v.looping, v.paused, v.sync, v.data, v.bytes, v.play_len,
                 v.loop_start, v.loop_len, v.tag, v.channels, v.rate, v.align, v.bits, v.freq, v.pos, p);
    }
    if (a[1]) W32(a[1], p);
    if (a[2]) W32(a[2], v.play_len ? (p + BytesOf(v, 64 * 4)) % v.play_len : 0);
    return 0;
}
BUFFER(SetCurrentPosition, 2) {
    v.pos = FramesOf(v, a[1]);
    return 0;
}
BUFFER(Lock, 8) {
    uint32_t off = a[1], n = a[2];
    if (a[7] & 1) n = v.bytes;  // DSBLOCK_ENTIREBUFFER
    if (!v.bytes) return 0x80004005u;  // E_FAIL
    off %= v.bytes;
    uint32_t first = std::min(n, v.bytes - off);
    W32(a[3], v.data + off);
    W32(a[4], first);
    if (a[5]) W32(a[5], n > first ? v.data : 0);
    if (a[6]) W32(a[6], n > first ? n - first : 0);
    return 0;
}
BUFFER(SetVolume, 2) {
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) LOGI("DSMIX buffer SetVolume %d mB", int32_t(a[1]));
    v.volume = Db(int32_t(a[1]));
    return 0;
}
BUFFER(SetFrequency, 2) {
    v.freq = a[1];
    return 0;
}
BUFFER(SetFilter, 2) { return 0; }
BUFFER(SetHeadroom, 2) {
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) LOGI("DSMIX buffer SetHeadroom %u", a[1]);
    v.headroom = Db(-int32_t(a[1]));
    return 0;
}
BUFFER(SetMixBinVolumes, 2) {
    SetBinVolumes(v, a[1]);
    return 0;
}
BUFFER(SetMixBins, 2) {
    SetBins(v, a[1]);
    return 0;
}
BUFFER(SetMaxDistance, 3) {
    v.max_dist = F32(a[1]);
    return 0;
}
BUFFER(SetMinDistance, 3) {
    v.min_dist = F32(a[1]);
    return 0;
}
BUFFER(SetPosition, 5) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(a[1 + i]);
    return 0;
}
BUFFER(SetVelocity, 5) { return 0; }
BUFFER(SetI3DL2Source, 3) { return 0; }
// (this, DS3DBUFFER, apply): position at +4, distances at +0x34 and +0x38, mode at +0x3C
BUFFER(SetAllParameters, 3) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(R32(a[1] + 4 + i * 4));
    v.min_dist = F32(R32(a[1] + 0x34));
    v.max_dist = F32(R32(a[1] + 0x38));
    v.mode = R32(a[1] + 0x3C);
    return 0;
}
// (this, points, count, apply)
BUFFER(SetRolloffCurve, 4) {
    v.curve.clear();
    for (uint32_t i = 0; a[1] && i < std::min<uint32_t>(a[2], 64); i++) v.curve.push_back(F32(R32(a[1] + i * 4)));
    return 0;
}
BUFFER(SetOutputBuffer, 2) { return 0; }  // the voice keeps its own mix bins
BUFFER(SetFormat, 2) {
    ReadFormat(v, a[1]);
    if (TraceCursor() && !v.rate)
        LOGI("dsound: zero-rate setformat obj=%08X format=%08X tag=%X channels=%u align=%u bits=%u",
             v.obj, a[1], v.tag, v.channels, v.align, v.bits);
    v.freq = 0;
    v.block = -1;
    return 0;
}

// streams, the object carries the XDK's own vtable

HLE_STDCALL(DirectSoundCreateStream, 2) {
    XDK_REQUIRE("dsound", XDK_KEY(CDirectSoundStream_Vtable), XDK_KEY(CDirectSoundStream_Vtable2),
                XDK_DATA(DSound_StreamVtable), XDK_DATA(DSound_StreamVtable2));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Start();
    uint32_t desc = a[0];
    uint32_t obj = mem::AllocSystem(0x80);
    std::memset(HostPtr(obj), 0, 0x80);
    W32(obj + XDK_CDirectSoundStream_Vtable, kStreamVtable);
    W32(obj + XDK_CDirectSoundStream_Vtable2, kStreamVtable2);
    Voice& v = g_voices[obj];
    v.obj = obj;
    v.stream = true;
    uint32_t flags = R32(desc);
    v.max_packets = std::max<uint32_t>(R32(desc + 4), 1);
    ReadFormat(v, R32(desc + 8));
    v.callback = R32(desc + 12);
    v.context = R32(desc + 16);
    SetBins(v, R32(desc + 20));
    v.is3d = flags & 0x10;  // DSBCAPS_CTRL3D
    v.headroom = DefaultHeadroom(flags);
    g_stat_streams++;
    LOGI("dsound: stream #%llu obj=%08X tag=%X ch=%u rate=%u bits=%u align=%u maxpk=%u flags=%08X bins=%u cb=%08X", (unsigned long long)g_stat_streams, obj, v.tag, v.channels, v.rate, v.bits, v.align, v.max_packets, flags, v.nbins, v.callback);
    W32(a[1], obj);
    return 0;
}

#define STREAM(name, nargs)                                     \
    static uint32_t str_##name(Voice& v, const Args& a);        \
    HLE_STDCALL(CDirectSoundStream_##name, nargs) {             \
        uint32_t r;                                             \
        std::vector<Done> flushed;                              \
        {                                                       \
            std::lock_guard<std::recursive_mutex> lock(g_lock); \
            Voice* v = Find(a[0]);                              \
            r = v ? str_##name(*v, a) : 0x80004005u;            \
            flushed.swap(t_flushed);                            \
        }                                                       \
        Run(ctx, flushed);                                      \
        return r;                                               \
    }                                                           \
    static uint32_t str_##name([[maybe_unused]] Voice& v, [[maybe_unused]] const Args& a)

// the stream's callbacks still queued and those of its flushed packets, in order, go to the calling thread
static void FlushStream(Voice& v) {
    for (auto& pk : v.packets) Complete(v, pk, kFlushed);
    v.packets.clear();
    v.pos = 0;
    for (auto it = g_done.begin(); it != g_done.end();) {
        if (it->voice != v.obj) {
            ++it;
            continue;
        }
        t_flushed.push_back(*it);
        it = g_done.erase(it);
    }
    Deactivate(v);
}

STREAM(AddRef, 1) { return uint32_t(++v.refs); }
STREAM(SetFormat, 2) {
    FlushStream(v);
    ReadFormat(v, a[1]);
    v.freq = 0;  // the XDK sets the pitch back to the new format's own rate
    v.block = -1;
    return 0;
}
STREAM(Release, 1) {
    if (--v.refs > 0) return uint32_t(v.refs);
    FlushStream(v);
    uint32_t obj = v.obj;
    g_voices.erase(obj);
    mem::FreeSystem(obj);
    return 0;
}
STREAM(GetInfo, 2) {
    uint32_t info = a[1];
    W32(info, 0x3);  // fixed sample size, fixed packet alignment
    W32(info + 4, v.tag == 0x69 ? 36u * v.channels : v.align);
    W32(info + 8, 0);
    W32(info + 12, 0);
    return 0;
}
STREAM(GetStatus, 2) {
    g_stat_getstatus++;
    W32(a[1], v.packets.size() < v.max_packets ? 1u : 0u);  // XMEDIASTATUS_ACCEPT_INPUT
    return 0;
}
STREAM(Process, 3) {
    uint32_t in = a[1];
    if (!in) return 0;
    Packet pk{R32(in), R32(in + 4), R32(in + 8), R32(in + 12), R32(in + 16)};
    g_stat_process++;
    g_stat_process_bytes += pk.size;
    LOG_FIRST(24, "dsound: process #%llu obj=%08X data=%08X size=%u tag=%X ch=%u rate=%u queued=%u", (unsigned long long)g_stat_process, v.obj, pk.data, pk.size, v.tag, v.channels, v.rate, unsigned(v.packets.size()) + 1);
    if (pk.completed_ptr) W32(pk.completed_ptr, 0);
    if (pk.status_ptr) W32(pk.status_ptr, kPacketPending);
    v.packets.push_back(pk);
    v.active = true;
    v.ending = false;
    return 0;
}
STREAM(Discontinuity, 1) {
    if (!v.packets.empty()) v.ending = true;
    else if (v.active) FlushStream(v);
    return 0;
}
STREAM(Flush, 1) {
    FlushStream(v);
    return 0;
}
STREAM(FlushEx, 4) {
    if (a[3] && !v.active) return 0;
    FlushStream(v);
    return 0;
}
STREAM(Pause, 2) {
    v.paused = a[1] == 1;
    v.sync = a[1] == 2;
    return 0;
}
STREAM(SetVolume, 2) {
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX") && v.volume != Db(int32_t(a[1]))) LOGI("DSMIX stream SetVolume %d mB", int32_t(a[1]));
    v.volume = Db(int32_t(a[1]));
    return 0;
}
STREAM(SetFrequency, 2) {
    v.freq = a[1];
    return 0;
}
STREAM(SetFilter, 2) { return 0; }
// the library's own writes voice registers a host stream does not have; envelopes are not played
HLE_STDCALL(IDirectSoundStream_SetEG, 2) { return 0; }
STREAM(SetHeadroom, 2) {
    if (XBE_GETENV("XBE_TRACE_DSOUND_MIX")) LOGI("DSMIX stream SetHeadroom %u", a[1]);
    v.headroom = Db(-int32_t(a[1]));
    return 0;
}
STREAM(SetMixBinVolumes, 2) {
    SetBinVolumes(v, a[1]);
    return 0;
}
STREAM(SetMixBins, 2) {
    SetBins(v, a[1]);
    return 0;
}
STREAM(SetMaxDistance, 3) {
    v.max_dist = F32(a[1]);
    return 0;
}
STREAM(SetMinDistance, 3) {
    v.min_dist = F32(a[1]);
    return 0;
}
STREAM(SetPosition, 5) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(a[1 + i]);
    return 0;
}
STREAM(SetVelocity, 5) { return 0; }
STREAM(SetI3DL2Source, 3) { return 0; }
