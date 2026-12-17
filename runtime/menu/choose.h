#pragma once
// menu.cpp's side of choose.cpp: the game's location, its Choose Game screen and the file browser.
#include <string>
#include <vector>

#include "menu/menu.h"

namespace menu::choose {

void Setup();                        // where the game is: the one chosen before, else the assets folder
void Poll(app::Launcher& l);         // the probe's answer, before the game's poll
void TakePick(app::Launcher& l);     // the system dialog's answer, after the game's poll
bool Busy();                         // the probe is running or a system dialog is open
bool PlayEnabled(const Game& g);     // something was found, or is still being looked for
std::vector<Line> Lines(const Game& g);  // the game's state: Play's panel and the Game item's
void Play(app::Launcher& l);         // remember a chosen game, then start
void GameScreen(const Game& g, bool input);
void BrowserScreen(app::Launcher& l, bool input);

}  // namespace menu::choose
