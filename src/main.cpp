#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>

using namespace geode::prelude;

// 20 entradas (6 estado do player + 14 raios localizadores) -> 24 ocultos -> 1 saída
struct Brain {
    std::array<std::array<float, 24>, 20> w1{};
    std::array<float, 24> b1{};
    std::array<float, 24> w2{};
    float b2 = -0.10f;
    float fitness = 0.0f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int i = 0; i < 20; i++)
            for (int j = 0; j < 24; j++)
                w1.at(i).at(j) = dist(rng);
        for (int j = 0; j < 24; j++) {
            b1.at(j) = dist(rng);
            w2.at(j) = dist(rng);
        }
        b2 = -0.10f;
        fitness = 0.0f;
    }

    void mutate(float rate = 0.28f) {
        static std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, rate);
        std::uniform_int_distribution<int> chance(0, 99);
        for (int i = 0; i < 20; i++)
            for (int j = 0; j < 24; j++)
                if (chance(rng) < 35) w1.at(i).at(j) += dist(rng);
        for (int j = 0; j < 24; j++) {
            if (chance(rng) < 35) b1.at(j) += dist(rng);
            if (chance(rng) < 35) w2.at(j) += dist(rng);
        }
        if (chance(rng) < 35) b2 += dist(rng);
        fitness = 0.0f;
    }

    float evaluate(const std::array<float, 20>& in) const {
        std::array<float, 24> h{};
        for (int j = 0; j < 24; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 20; i++) s += in.at(i) * w1.at(i).at(j);
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 24; j++) out += h.at(j) * w2.at(j);
        return out;
    }
};

struct RayHit {
    float dist = 1.0f;
    int type = 0; // 0=livre, 1=chão/plataforma segura, 2=espinho/parede frontal, 3=orbe/pad/portal
    CCPoint endPos{};
};

static constexpr int NUM_RAYS = 14;
static constexpr float BASE_RAY_LEN = 340.0f;
static constexpr int POP_SIZE = 12;

static std::array<Brain, POP_SIZE> g_pop;
static int g_idx = 0;
static int g_gen = 1;
static int g_stagnantGens = 0;
static int g_currentLevelId = -1;
static float g_bestDist = 0.0f;
static float g_startX = 0.0f;
static int g_clicksThisRun = 0;
static bool g_init = false;
static bool g_aiOn = true;
static bool g_linesOn = true;
static bool g_turboOn = false;
static bool g_assistOn = true;
static bool g_hold = false;
static int g_holdFrames = 0;

static CCLabelBMFont* g_label = nullptr;
static CCDrawNode* g_radar = nullptr;
static auto getBrainPath(int levelId) {
    return (Mod::get()->getSaveDir() / fmt::format("brain_lvl_{}.bin", levelId)).string();
}

static void saveBestBrain(const Brain& best) {
    if (g_currentLevelId < 0) return;
    std::ofstream out(getBrainPath(g_currentLevelId), std::ios::binary);
    if (out.is_open()) {
        out.write(reinterpret_cast<const char*>(&best), sizeof(Brain));
        out.write(reinterpret_cast<const char*>(&g_bestDist), sizeof(float));
        out.write(reinterpret_cast<const char*>(&g_gen), sizeof(int));
    }
}

static bool loadBestBrain(Brain& outBrain, int levelId) {
    std::ifstream in(getBrainPath(levelId), std::ios::binary);
    if (in.is_open()) {
        Brain tempBrain;
        float tempDist = 0.0f;
        int tempGen = 1;
        in.read(reinterpret_cast<char*>(&tempBrain), sizeof(Brain));
        in.read(reinterpret_cast<char*>(&tempDist), sizeof(float));
        in.read(reinterpret_cast<char*>(&tempGen), sizeof(int));
        if (in.good() && tempGen >= 1 && tempDist >= 0.0f) {
            outBrain = tempBrain;
            g_bestDist = tempDist;
            g_gen = tempGen;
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
            g_pop.at(i).mutate((i < 6) ? 0.16f : 0.42f);
        }
    } else {
        for (int i = 0; i < POP_SIZE; i++) g_pop.at(i).randomize();
        g_gen = 1;
        g_bestDist = 0.0f;
    }
    g_idx = 0;
    g_stagnantGens = 0;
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

    float boost = (g_stagnantGens >= 3) ? 1.75f : 1.0f;
    for (int i = 2; i < POP_SIZE; i++) {
        if (i == POP_SIZE - 1 && g_stagnantGens >= 4) {
            g_pop.at(i).randomize();
        } else {
            g_pop.at(i) = (i % 2 == 0) ? b1 : b2;
            g_pop.at(i).mutate(((i < 6) ? 0.16f : 0.48f) * boost);
        }
    }
    g_gen++;
    g_stagnantGens++;
    g_idx = 0;
}

class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void update(float dt) {
        GJBaseGameLayer::update(dt);
        if (!g_aiOn || !m_player1 || m_player1->m_isDead || !g_init) return;

        CCPoint pPos = m_player1->getPosition();
        float speedMult = std::max(static_cast<float>(m_player1->m_playerSpeed), 0.7f);
        float rayLen = BASE_RAY_LEN * speedMult;

        std::array<float, NUM_RAYS> angs = {
            -1.45f, -1.20f, -0.95f, -0.70f, -0.48f, -0.28f, -0.10f,
             0.05f,  0.22f,  0.42f,  0.65f,  0.90f,  1.18f,  1.45f
        };

        float groundY = 90.0f;
        std::array<RayHit, NUM_RAYS> rays{};
        for (int r = 0; r < NUM_RAYS; r++) {
            float a = angs.at(r);
            float sinA = std::sin(a);
            float cosA = std::cos(a);
            rays.at(r).dist = 1.0f;
            rays.at(r).type = 0;
            rays.at(r).endPos = ccp(pPos.x + cosA * rayLen, pPos.y + sinA * rayLen);

            if (sinA < -0.1f && pPos.y > groundY) {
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

        if (m_objects) {
            for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
                if (!obj) continue;
                CCRect rect = obj->getObjectRect();
                float dx = rect.getMidX() - pPos.x;
                if (dx < -20.0f || dx > rayLen) continue;
                float dy = rect.getMidY() - pPos.y;
                if (std::abs(dy) > rayLen) continue;

                auto t = obj->m_objectType;
                int cat = 0;
                if (t == GameObjectType::Hazard) {
                    cat = 2;
                } else if (t == GameObjectType::Solid) {
                    cat = (rect.getMaxY() > pPos.y - 10.0f && rect.getMinY() < pPos.y + 38.0f) ? 2 : 1;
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

                if (cat == 2 && dx > 10.0f && dx < (115.0f * speedMult) && std::abs(dy) < 28.0f) {
                    imminentDanger = true;
                }

                if (cat == 3 && d < 88.0f &&
                    t != GameObjectType::YellowJumpPad && t != GameObjectType::PinkJumpPad &&
                    t != GameObjectType::RedJumpPad && t != GameObjectType::GravityPad) {
                    orbNearby = true;
                }

                float oAng = std::atan2(dy, dx);
                float halfSize = std::max(std::max(rect.size.width, rect.size.height) * 0.52f, 14.0f);

                for (int r = 0; r < NUM_RAYS; r++) {
                    float tol = halfSize / std::max(d, 18.0f);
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
        if (g_radar) {
            g_radar->clear();
            if (g_linesOn) {
                for (int r = 0; r < NUM_RAYS; r++) {
                    ccColor4F col = {0.7f, 0.7f, 0.7f, 0.20f};
                    if (rays.at(r).type == 1) col = {0.1f, 1.0f, 0.2f, 0.75f};
                    else if (rays.at(r).type == 2) col = {1.0f, 0.15f, 0.15f, 0.92f};
                    else if (rays.at(r).type == 3) col = {1.0f, 0.9f, 0.1f, 0.92f};
                    g_radar->drawSegment(pPos, rays.at(r).endPos, 1.3f, col);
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

        std::array<float, 20> in{};
        in.at(0) = static_cast<float>(m_player1->m_yVelocity) / 20.0f;
        in.at(1) = m_player1->m_isUpsideDown ? -1.0f : 1.0f;
        in.at(2) = m_player1->m_isOnGround ? 1.0f : 0.0f;
        in.at(3) = mode / 7.0f;
        in.at(4) = g_hold ? 1.0f : 0.0f;
        in.at(5) = speedMult / 2.0f;

        for (int r = 0; r < NUM_RAYS; r++) {
            float prox = 1.0f - rays.at(r).dist;
            if (rays.at(r).type == 2) in.at(6 + r) = -prox;
            else if (rays.at(r).type == 1) in.at(6 + r) = prox;
            else if (rays.at(r).type == 3) in.at(6 + r) = prox * 1.5f;
            else in.at(6 + r) = 0.0f;
        }

        float score = g_pop.at(g_idx).evaluate(in);
        if (g_assistOn && imminentDanger) score += 0.35f;
        bool press = score > 0.15f;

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
                    g_clicksThisRun++;
                }
            }
        } else {
            if (press && !g_hold) {
                this->handleButton(true, 1, true);
                g_hold = true;
                g_clicksThisRun++;
            } else if (!press && g_hold) {
                this->handleButton(false, 1, true);
                g_hold = false;
            }
        }

        if (g_label) {
            auto txt = fmt::format("Gen:{} ({}/{}) | Rec:{:.0f}m", g_gen, g_idx + 1, POP_SIZE, g_bestDist / 30.0f);
            g_label->setString(txt.c_str());
        }
    }
};

class $modify(AIPlayLayer, PlayLayer) {
    void onToggleAI(CCObject*) {
        g_aiOn = !g_aiOn;
        if (!g_aiOn && g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        if (g_radar) g_radar->setVisible(g_aiOn && g_linesOn);
        if (g_label) g_label->setString(g_aiOn ? "IA [ON]" : "IA [OFF]");
    }

    void onToggleLines(CCObject*) {
        g_linesOn = !g_linesOn;
        if (g_radar) g_radar->setVisible(g_aiOn && g_linesOn);
    }

    void onToggleTurbo(CCObject*) {
        g_turboOn = !g_turboOn;
        if (g_label) g_label->setString(g_turboOn ? "TURBO [ON]" : "TURBO [OFF]");
    }

    void onToggleAssist(CCObject*) {
        g_assistOn = !g_assistOn;
        if (g_label) g_label->setString(g_assistOn ? "ASSIST [ON]" : "ASSIST [OFF]");
    }

    void onResetAI(CCObject*) {
        initPop(g_currentLevelId, true);
        saveBestBrain(g_pop.at(0));
        if (g_label) g_label->setString("IA Resetada! Gen: 1");
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();
        int lvlId = m_level ? m_level->m_levelID.value() : 0;
        if (!g_init || g_currentLevelId != lvlId) {
            initPop(lvlId, false);
        }
        g_startX = m_player1 ? m_player1->getPositionX() : 0.0f;

        g_radar = CCDrawNode::create();
        if (m_objectLayer) m_objectLayer->addChild(g_radar, 1000);
        else this->addChild(g_radar, 100);

        auto ws = CCDirector::sharedDirector()->getWinSize();
        g_label = CCLabelBMFont::create("Gen:1 (1/12) | Rec:0m", "bigFont.fnt");
        g_label->setScale(0.35f);
        g_label->setPosition({ws.width / 2, ws.height - 15.0f});
        g_label->setOpacity(200);
        this->addChild(g_label, 100);

        auto menu = CCMenu::create();
        menu->setPosition({0, 0});
        this->addChild(menu, 101);

        auto makeBtn = [&](const char* title, float y, SEL_MenuHandler cb) {
            auto lbl = CCLabelBMFont::create(title, "bigFont.fnt");
            lbl->setScale(0.26f);
            auto btn = CCMenuItemSpriteExtra::create(lbl, this, cb);
            btn->setPosition({48.0f, y});
            menu->addChild(btn);
        };

        makeBtn("[IA ON/OFF]", ws.height - 14.0f, menu_selector(AIPlayLayer::onToggleAI));
        makeBtn("[LINHAS]",    ws.height - 28.0f, menu_selector(AIPlayLayer::onToggleLines));
        makeBtn("[TURBO]",     ws.height - 42.0f, menu_selector(AIPlayLayer::onToggleTurbo));
        makeBtn("[ASSIST]",    ws.height - 56.0f, menu_selector(AIPlayLayer::onToggleAssist));
        makeBtn("[RESET IA]",  ws.height - 70.0f, menu_selector(AIPlayLayer::onResetAI));
    }

    void onQuit() {
        g_label = nullptr;
        g_radar = nullptr;
        if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        PlayLayer::onQuit();
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        g_holdFrames = 0;
        g_clicksThisRun = 0;
        g_startX = m_player1 ? m_player1->getPositionX() : 0.0f;
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        if (player == m_player1 && g_aiOn && g_init) {
            if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
            g_holdFrames = 0;

            float endX = m_player1->getPositionX();
            float progress = std::max(0.0f, endX - g_startX);
            g_pop.at(g_idx).fitness = progress - (g_clicksThisRun * 0.35f);

            if (endX > g_bestDist) {
                g_bestDist = endX;
                g_stagnantGens = 0;
                saveBestBrain(g_pop.at(g_idx));
            }
            g_clicksThisRun = 0;

            g_idx++;
            if (g_idx >= POP_SIZE) evolvePop();

            if (g_turboOn) {
                this->resetLevel();
            }
        }
    }
};
