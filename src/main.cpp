#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>

using namespace geode::prelude;

// 21 entradas (9 estado/parede/grupo de espinhos + 12 raios) -> 18 ocultos -> 1 saída
struct Brain {
    std::array<std::array<float, 18>, 21> w1{};
    std::array<float, 18> b1{};
    std::array<float, 18> w2{};
    float b2 = -0.55f;
    float fitness = 0.0f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.85f, 0.85f);
        for (int i = 0; i < 21; i++)
            for (int j = 0; j < 18; j++)
                w1.at(i).at(j) = dist(rng);
        for (int j = 0; j < 18; j++) {
            b1.at(j) = dist(rng) * 0.3f;
            w2.at(j) = dist(rng);
        }
        b2 = -0.55f;
        fitness = 0.0f;
    }

    void mutate(float rate = 0.25f) {
        static std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, rate);
        std::uniform_int_distribution<int> chance(0, 99);
        for (int i = 0; i < 21; i++)
            for (int j = 0; j < 18; j++)
                if (chance(rng) < 32) w1.at(i).at(j) += dist(rng);
        for (int j = 0; j < 18; j++) {
            if (chance(rng) < 32) b1.at(j) += dist(rng);
            if (chance(rng) < 32) w2.at(j) += dist(rng);
        }
        if (chance(rng) < 25) b2 += dist(rng) * 0.5f;
        fitness = 0.0f;
    }

    float evaluate(const std::array<float, 21>& in) const {
        std::array<float, 18> h{};
        for (int j = 0; j < 18; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 21; i++) s += in.at(i) * w1.at(i).at(j);
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 18; j++) out += h.at(j) * w2.at(j);
        return out;
    }

    void trainStep(const std::array<float, 21>& in, float target, float lr = 0.04f) {
        std::array<float, 18> h{};
        for (int j = 0; j < 18; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 21; i++) s += in.at(i) * w1.at(i).at(j);
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 18; j++) out += h.at(j) * w2.at(j);

        float err = target - out;
        b2 += lr * err;
        for (int j = 0; j < 18; j++) {
            float gradH = err * w2.at(j) * (1.0f - h.at(j) * h.at(j));
            w2.at(j) += lr * err * h.at(j);
            b1.at(j) += lr * gradH;
            for (int i = 0; i < 21; i++) {
                w1.at(i).at(j) += lr * gradH * in.at(i);
            }
        }
    }
};
struct RayHit {
    float dist = 1.0f;
    int type = 0; // 0=livre, 1=plataforma segura, 2=espinho/parede, 3=orbe/pad
    CCPoint endPos{};
};

static constexpr int NUM_RAYS = 12;
static constexpr float BASE_RAY_LEN = 340.0f;
static constexpr int POP_SIZE = 10;

static std::array<Brain, POP_SIZE> g_pop;
static int g_idx = 0;
static int g_gen = 1;
static int g_stagnantGens = 0;
static int g_currentLevelId = -1;
static float g_bestFitness = 0.0f;
static float g_bestPercent = 0.0f;
static float g_startX = 0.0f;
static int g_clicksThisRun = 0;

static float g_lastAliveX = 0.0f;
static float g_lastAliveY = 0.0f;
static float g_lastAlivePct = 0.0f;

static float g_lastDeathX = -1.0f;
static float g_lastDeathY = 0.0f;
static float g_lastDeathPct = 0.0f;
static bool g_diedWhileHolding = false;
static int g_sameSpotDeaths = 0;

static bool g_init = false;
static bool g_aiOn = true;
static bool g_linesOn = true;
static bool g_turboOn = false;
static bool g_assistOn = false;
static bool g_pendingReset = false;
static float g_speedScale = 1.0f;
static bool g_hold = false;
static int g_holdFrames = 0;
static bool g_humanHolding = false;

static CCLabelBMFont* g_label = nullptr;
static CCDrawNode* g_radar = nullptr;

static auto getBrainPath(int levelId) {
    return (Mod::get()->getSaveDir() / fmt::format("brain_v6_lvl_{}.bin", levelId)).string();
}

static void saveBestBrain(const Brain& best) {
    if (g_currentLevelId < 0) return;
    std::ofstream out(getBrainPath(g_currentLevelId), std::ios::binary);
    if (out.is_open()) {
        out.write(reinterpret_cast<const char*>(&best), sizeof(Brain));
        out.write(reinterpret_cast<const char*>(&g_bestFitness), sizeof(float));
        out.write(reinterpret_cast<const char*>(&g_bestPercent), sizeof(float));
        out.write(reinterpret_cast<const char*>(&g_gen), sizeof(int));
        out.write(reinterpret_cast<const char*>(&g_lastDeathX), sizeof(float));
        out.write(reinterpret_cast<const char*>(&g_lastDeathY), sizeof(float));
        out.write(reinterpret_cast<const char*>(&g_lastDeathPct), sizeof(float));
    }
}

static bool loadBestBrain(Brain& outBrain, int levelId) {
    std::ifstream in(getBrainPath(levelId), std::ios::binary);
    if (in.is_open()) {
        Brain tempBrain;
        float tempFit = 0.0f, tempPct = 0.0f;
        float tempDX = -1.0f, tempDY = 0.0f, tempDPct = 0.0f;
        int tempGen = 1;
        in.read(reinterpret_cast<char*>(&tempBrain), sizeof(Brain));
        in.read(reinterpret_cast<char*>(&tempFit), sizeof(float));
        in.read(reinterpret_cast<char*>(&tempPct), sizeof(float));
        in.read(reinterpret_cast<char*>(&tempGen), sizeof(int));
        in.read(reinterpret_cast<char*>(&tempDX), sizeof(float));
        in.read(reinterpret_cast<char*>(&tempDY), sizeof(float));
        in.read(reinterpret_cast<char*>(&tempDPct), sizeof(float));
        if (in.good() && tempGen >= 1 && tempFit >= 0.0f) {
            outBrain = tempBrain;
            g_bestFitness = tempFit;
            g_bestPercent = tempPct;
            g_gen = tempGen;
            g_lastDeathX = tempDX;
            g_lastDeathY = tempDY;
            g_lastDeathPct = tempDPct;
            return true;
        }
    }
    return false;
}

static void initPop(int levelId, bool forceFresh = false) {
    g_currentLevelId = levelId;
    Brain loaded;
    if (!forceFresh && loadBestBrain(loaded, levelId)) {
        g_pop.at(0) = loaded;
        for (int i = 1; i < POP_SIZE; i++) {
            g_pop.at(i) = loaded;
            g_pop.at(i).mutate((i < 5) ? 0.14f : 0.36f);
        }
    } else {
        for (int i = 0; i < POP_SIZE; i++) g_pop.at(i).randomize();
        g_gen = 1;
        g_bestFitness = 0.0f;
        g_bestPercent = 0.0f;
        g_lastDeathX = -1.0f;
        g_lastDeathY = 0.0f;
        g_lastDeathPct = 0.0f;
    }
    g_idx = 0;
    g_stagnantGens = 0;
    g_sameSpotDeaths = 0;
    g_clicksThisRun = 0;
    g_init = true;
}

static void evolvePop() {
    std::sort(g_pop.begin(), g_pop.end(), [](const Brain& a, const Brain& b) {
        return a.fitness > b.fitness;
    });
    Brain b1 = g_pop.at(0);
    Brain b2 = g_pop.at(1);
    g_pop.at(0) = b1;
    g_pop.at(1) = b2;

    float boost = (g_stagnantGens >= 2) ? 1.75f : 1.0f;
    for (int i = 2; i < POP_SIZE; i++) {
        if (i == POP_SIZE - 1 && g_stagnantGens >= 3) {
            g_pop.at(i).randomize();
        } else {
            g_pop.at(i) = (i % 2 == 0) ? b1 : b2;
            g_pop.at(i).mutate(((i < 5) ? 0.15f : 0.42f) * boost);
        }
    }
    g_gen++;
    g_stagnantGens++;
    g_idx = 0;
}
class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void handleButton(bool down, int button, bool isPlayer1) {
        GJBaseGameLayer::handleButton(down, button, isPlayer1);
        if (isPlayer1 && button == 1 && !g_aiOn) {
            g_humanHolding = down;
        }
    }

    void update(float dt) {
        if (g_pendingReset) {
            g_pendingReset = false;
            if (auto* pl = PlayLayer::get()) {
                pl->resetLevel();
                return;
            }
        }

        GJBaseGameLayer::update(dt);
        if (!m_player1 || m_player1->m_isDead || !g_init) return;

        CCPoint pPos = m_player1->getPosition();

        if (pPos.x > 10.0f) {
            g_lastAliveX = pPos.x;
            g_lastAliveY = pPos.y;
            if (auto* pl = PlayLayer::get()) {
                g_lastAlivePct = pl->getCurrentPercent();
            }
        }

        float speedMult = std::max(static_cast<float>(m_player1->m_playerSpeed), 0.7f);
        float rayLen = BASE_RAY_LEN * speedMult;

        std::array<float, NUM_RAYS> angs = {
            -1.40f, -1.10f, -0.80f, -0.55f, -0.32f, -0.12f,
             0.05f,  0.25f,  0.48f,  0.75f,  1.05f,  1.35f
        };

        float groundY = 105.0f;
        std::array<RayHit, NUM_RAYS> rays{};
        for (int r = 0; r < NUM_RAYS; r++) {
            float a = angs.at(r);
            float sinA = std::sin(a);
            float cosA = std::cos(a);
            rays.at(r).dist = 1.0f;
            rays.at(r).type = 0;
            rays.at(r).endPos = ccp(pPos.x + cosA * rayLen, pPos.y + sinA * rayLen);

            if (sinA < -0.10f && pPos.y > groundY) {
                float dGround = (groundY - pPos.y) / sinA;
                if (dGround > 0.0f && dGround < rayLen) {
                    rays.at(r).dist = dGround / rayLen;
                    rays.at(r).type = 1;
                    rays.at(r).endPos = ccp(pPos.x + cosA * dGround, groundY);
                }
            }
        }

        bool orbNearby = false;
        bool imminentDanger = false;

        float nearestWallProx = 0.0f;
        int spikeClusterCount = 0;
        float firstSpikeX = 999999.0f;
        float lastSpikeX = -1.0f;

        if (m_objects) {
            for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
                if (!obj) continue;
                CCPoint oPos = obj->getPosition();
                float dx = oPos.x - pPos.x;
                if (dx < -15.0f || dx > rayLen) continue;
                float dy = oPos.y - pPos.y;
                if (std::abs(dy) > rayLen) continue;

                auto t = obj->m_objectType;
                int cat = 0;
                if (t == GameObjectType::Hazard) {
                    cat = 2;
                    if (dx > 0.0f && dx < rayLen && std::abs(dy) < 65.0f) {
                        spikeClusterCount++;
                        if (oPos.x < firstSpikeX) firstSpikeX = oPos.x;
                        if (oPos.x > lastSpikeX) lastSpikeX = oPos.x;
                    }
                } else if (t == GameObjectType::Solid) {
                    if (dy > -10.0f && dy < 55.0f) {
                        cat = 2;
                        if (dx > 0.0f) {
                            float wProx = 1.0f - (dx / rayLen);
                            if (wProx > nearestWallProx) nearestWallProx = wProx;
                        }
                    } else {
                        cat = 1;
                    }
                } else if (
                    t == GameObjectType::YellowJumpRing || t == GameObjectType::PinkJumpRing ||
                    t == GameObjectType::RedJumpRing || t == GameObjectType::GravityRing ||
                    t == GameObjectType::DropRing || t == GameObjectType::DashRing ||
                    t == GameObjectType::YellowJumpPad || t == GameObjectType::PinkJumpPad ||
                    t == GameObjectType::RedJumpPad || t == GameObjectType::GravityPad
                ) {
                    cat = 3;
                }
                if (cat == 0) continue;

                float d = std::sqrt(dx * dx + dy * dy);
                if (d > rayLen || d < 1.0f) continue;

                if (cat == 2 && dx > 12.0f && dx < (110.0f * speedMult) && std::abs(dy) < 28.0f) {
                    imminentDanger = true;
                }

                if (cat == 3 && d < 85.0f &&
                    t != GameObjectType::YellowJumpPad && t != GameObjectType::PinkJumpPad &&
                    t != GameObjectType::RedJumpPad && t != GameObjectType::GravityPad) {
                    orbNearby = true;
                }

                CCRect rect = obj->getObjectRect();
                float halfW = std::max(rect.size.width * 0.5f, 16.0f);
                float oAng = std::atan2(dy, dx);

                for (int r = 0; r < NUM_RAYS; r++) {
                    float tol = halfW / std::max(d, 20.0f);
                    if (std::abs(oAng - angs.at(r)) <= tol) {
                        float nd = d / rayLen;
                        if (nd < rays.at(r).dist) {
                            rays.at(r).dist = nd;
                            rays.at(r).type = cat;
                            rays.at(r).endPos = ccp(
                                pPos.x + std::cos(angs.at(r)) * d,
                                pPos.y + std::sin(angs.at(r)) * d
                            );
                        }
                    }
                }
            }
        }

        float clusterSeverity = 0.0f;
        if (spikeClusterCount > 0 && firstSpikeX < 999999.0f) {
            float distToFirst = std::max(0.0f, firstSpikeX - pPos.x);
            float groupWidth = std::max(30.0f, (lastSpikeX - firstSpikeX) + 30.0f);
            float prox = 1.0f - std::min(distToFirst / rayLen, 1.0f);
            clusterSeverity = prox * std::min(groupWidth / 90.0f, 1.5f);
        }

        float deathAlert = 0.0f;
        if (g_lastDeathX > 15.0f) {
            float distToLastDeath = g_lastDeathX - pPos.x;
            if (distToLastDeath > 0.0f && distToLastDeath < (190.0f * speedMult)) {
                deathAlert = 1.0f - (distToLastDeath / (190.0f * speedMult));
            }
        }

        if (g_radar) {
            g_radar->clear();
            if (g_linesOn) {
                for (int r = 0; r < NUM_RAYS; r++) {
                    ccColor4F col = {0.7f, 0.7f, 0.7f, 0.22f};
                    if (rays.at(r).type == 1) col = {0.1f, 1.0f, 0.2f, 0.78f};
                    else if (rays.at(r).type == 2) col = {1.0f, 0.15f, 0.15f, 0.95f};
                    else if (rays.at(r).type == 3) col = {1.0f, 0.9f, 0.1f, 0.95f};
                    g_radar->drawSegment(pPos, rays.at(r).endPos, 1.4f, col);
                }
                if (g_lastDeathX > 15.0f && std::abs(g_lastDeathX - pPos.x) < 450.0f) {
                    ccColor4F dCol = {1.0f, 0.0f, 0.8f, 0.95f};
                    g_radar->drawSegment(ccp(g_lastDeathX - 14, g_lastDeathY - 14), ccp(g_lastDeathX + 14, g_lastDeathY + 14), 2.2f, dCol);
                    g_radar->drawSegment(ccp(g_lastDeathX - 14, g_lastDeathY + 14), ccp(g_lastDeathX + 14, g_lastDeathY - 14), 2.2f, dCol);
                }
            }
        }

        float mode = 0.0f;
        bool tapMode = true;
        if (m_player1->m_isShip) { mode = 1.0f; tapMode = false; }
        else if (m_player1->m_isBall) mode = 2.0f;
        else if (m_player1->m_isBird) mode = 3.0f;
        else if (m_player1->m_isDart) { mode = 4.0f; tapMode = false; }
        else if (m_player1->m_isRobot) { mode = 5.0f; tapMode = false; }
        else if (m_player1->m_isSpider) mode = 6.0f;
        else if (m_player1->m_isSwing) mode = 7.0f;

        std::array<float, 21> in{};
        in.at(0) = static_cast<float>(m_player1->m_yVelocity) / 20.0f;
        in.at(1) = m_player1->m_isUpsideDown ? -1.0f : 1.0f;
        in.at(2) = m_player1->m_isOnGround ? 1.0f : 0.0f;
        in.at(3) = mode / 7.0f;
        in.at(4) = (g_aiOn ? g_hold : g_humanHolding) ? 1.0f : 0.0f;
        in.at(5) = speedMult / 2.0f;
        in.at(6) = deathAlert;
        in.at(7) = nearestWallProx;
        in.at(8) = clusterSeverity;

        for (int r = 0; r < NUM_RAYS; r++) {
            float prox = 1.0f - rays.at(r).dist;
            if (rays.at(r).type == 2) in.at(9 + r) = -prox;
            else if (rays.at(r).type == 1) in.at(9 + r) = prox;
            else if (rays.at(r).type == 3) in.at(9 + r) = prox * 1.5f;
            else in.at(9 + r) = 0.0f;
        }

        if (!g_aiOn) {
            float target = g_humanHolding ? 0.85f : -0.55f;
            g_pop.at(0).trainStep(in, target, 0.035f);
            if (g_label) {
                g_label->setString("IA [OFF] - Aprendendo com voce!");
            }
            return;
        }

        float score = g_pop.at(g_idx).evaluate(in);
        if (g_assistOn && imminentDanger) score += 0.45f;

        if (nearestWallProx > 0.62f) score += 0.25f;
        if (clusterSeverity > 0.75f) score += 0.20f;

        if (deathAlert > 0.25f && g_sameSpotDeaths >= 1) {
            if (!g_diedWhileHolding && deathAlert > (0.45f - std::min(g_sameSpotDeaths * 0.05f, 0.25f))) {
                score += 0.42f;
            } else if (g_diedWhileHolding && deathAlert < 0.65f) {
                score -= 0.42f;
            }
        }
        bool press = score > 0.20f;

        if (tapMode) {
            if (g_hold) {
                g_holdFrames++;
                if (g_holdFrames >= 3) {
                    this->handleButton(false, 1, true);
                    g_hold = false;
                    g_holdFrames = 0;
                }
            } else {
                bool canTap = m_player1->m_isOnGround || m_player1->m_isBird || m_player1->m_isSwing || orbNearby;
                if (press && canTap) {
                    this->handleButton(true, 1, true);
                    g_hold = true;
                    g_holdFrames = 0;
                }
            } else {
                bool canTap = m_player1->m_isOnGround || m_player1->m_isBird || m_player1->m_isSwing || orbNearby;
                if (press && canTap) {
                    this->handleButton(true, 1, true);
                    g_hold = true;
                    g_holdFrames = 0;                }
            } else {
                bool canTap = m_player1->m_isOnGround || m_player1->m_isBird || m_player1->m_isSwing || orbNearby;
                if (press && canTap) {
                    this->handleButton(true, 1, true);
                    g_hold = true;
                    g_holdFrames = 0;g_clicksThisRun++;}
```cpp
class $modify(AIPlayLayer, PlayLayer) {
    void onToggleAI(CCObject*) {
        g_aiOn = !g_aiOn;
        if (!g_aiOn && g_hold) {
            this->handleButton(false, 1, true);
            g_hold = false;
        }
        if (g_aiOn) {
            for (int i = 1; i < POP_SIZE; i++) {
                g_pop.at(i) = g_pop.at(0);
                g_pop.at(i).mutate((i < 5) ? 0.12f : 0.30f);
            }
            g_idx = 0;
            saveBestBrain(g_pop.at(0));
        }
        if (g_radar) g_radar->setVisible(g_linesOn);
    }

    void onToggleLines(CCObject*) {
        g_linesOn = !g_linesOn;
        if (g_radar) g_radar->setVisible(g_linesOn);
    }

    void onToggleTurbo(CCObject*) {
        g_turboOn = !g_turboOn;
    }

    void onToggleSpeed(CCObject*) {
        if (g_speedScale < 1.5f) g_speedScale = 2.0f;
        else if (g_speedScale < 2.5f) g_speedScale = 3.0f;
        else g_speedScale = 1.0f;
        CCDirector::sharedDirector()->getScheduler()->setTimeScale(g_speedScale);
    }

    void onToggleAssist(CCObject*) {
        g_assistOn = !g_assistOn;
    }

    void onResetAI(CCObject*) {
        initPop(g_currentLevelId, true);
        saveBestBrain(g_pop.at(0));
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();
        int lvlId = m_level ? m_level->m_levelID.value() : 0;
        if (!g_init || g_currentLevelId != lvlId) {
            initPop(lvlId, false);
        }
        g_startX = m_player1 ? m_player1->getPositionX() : 0.0f;
        g_lastAliveX = g_startX;
        g_lastAliveY = m_player1 ? m_player1->getPositionY() : 105.0f;
        g_lastAlivePct = 0.0f;
        CCDirector::sharedDirector()->getScheduler()->setTimeScale(g_speedScale);

        g_radar = CCDrawNode::create();
        if (m_objectLayer) m_objectLayer->addChild(g_radar, 1000);
        else this->addChild(g_radar, 100);

        auto ws = CCDirector::sharedDirector()->getWinSize();
        g_label = CCLabelBMFont::create("Gen:1 (1/10) | 0% (Rec:0% | Morte:0%)", "bigFont.fnt");
        g_label->setScale(0.30f);
        g_label->setPosition({ws.width / 2, ws.height - 14.0f});
        g_label->setOpacity(210);
        this->addChild(g_label, 100);

        auto menu = CCMenu::create();
        menu->setPosition({0, 0});
        this->addChild(menu, 101);

        auto makeBtn = [&](const char* title, float y, SEL_MenuHandler cb) {
            auto lbl = CCLabelBMFont::create(title, "bigFont.fnt");
            lbl->setScale(0.25f);
            auto btn = CCMenuItemSpriteExtra::create(lbl, this, cb);
            btn->setPosition({48.0f, y});
            menu->addChild(btn);
        };

        makeBtn("[IA ON/OFF]", ws.height - 13.0f, menu_selector(AIPlayLayer::onToggleAI));
        makeBtn("[LINHAS]",    ws.height - 26.0f, menu_selector(AIPlayLayer::onToggleLines));
        makeBtn("[TURBO]",     ws.height - 39.0f, menu_selector(AIPlayLayer::onToggleTurbo));
        makeBtn("[1x/2x/3x]",  ws.height - 52.0f, menu_selector(AIPlayLayer::onToggleSpeed));
        makeBtn("[ASSIST]",    ws.height - 65.0f, menu_selector(AIPlayLayer::onToggleAssist));
        makeBtn("[RESET IA]",  ws.height - 78.0f, menu_selector(AIPlayLayer::onResetAI));
    }

    void pauseGame(bool p0) {
        CCDirector::sharedDirector()->getScheduler()->setTimeScale(1.0f);
        PlayLayer::pauseGame(p0);
    }

    void resume() {
        PlayLayer::resume();
        if (g_aiOn) CCDirector::sharedDirector()->getScheduler()->setTimeScale(g_speedScale);
    }

    void onQuit() {
        g_label = nullptr;
        g_radar = nullptr;
        g_speedScale = 1.0f;
        CCDirector::sharedDirector()->getScheduler()->setTimeScale(1.0f);
        if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        PlayLayer::onQuit();
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        g_holdFrames = 0;
        g_clicksThisRun = 0;
        g_humanHolding = false;
        g_startX = m_player1 ? m_player1->getPositionX() : 0.0f;
        g_lastAliveX = g_startX;
        g_lastAlivePct = 0.0f;
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        if (player == m_player1 && g_aiOn && g_init) {
            float endX = (g_lastAliveX > 15.0f) ? g_lastAliveX : m_player1->getPositionX();
            float endY = (g_lastAliveY > 15.0f) ? g_lastAliveY : m_player1->getPositionY();
            float pct = this->getCurrentPercent();

            if (std::abs(endX - g_lastDeathX) < 45.0f) {
                g_sameSpotDeaths++;
            } else {
                g_sameSpotDeaths = 1;
            }
            g_lastDeathX = endX;
            g_lastDeathY = endY;
            g_lastDeathPct = pct;
            g_diedWhileHolding = g_hold || !m_player1->m_isOnGround;

            if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
            g_holdFrames = 0;

            float progress = std::max(0.0f, endX - g_startX);
            float fit = progress - (g_clicksThisRun * 0.25f);
            g_pop.at(g_idx).fitness = fit;

            if (fit > g_bestFitness || pct > g_bestPercent) {
                if (fit > g_bestFitness) g_bestFitness = fit;
                if (pct > g_bestPercent) g_bestPercent = pct;
                g_stagnantGens = 0;
                g_pop.at(0) = g_pop.at(g_idx);
            }
            saveBestBrain(g_pop.at(0));
            g_clicksThisRun = 0;

            g_idx++;
            if (g_idx >= POP_SIZE) evolvePop();

            if (g_turboOn) {
                g_pendingReset = true;
     
