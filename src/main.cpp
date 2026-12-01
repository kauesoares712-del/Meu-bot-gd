#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>

using namespace geode::prelude;

struct Brain {
    std::array<std::array<float, 18>, 22> w1{};
    std::array<float, 18> b1{};
    std::array<float, 18> w2{};
    float b2 = -0.45f;
    float fitness = 0.0f;

    void randomize() {
        static std::mt19937 rng(
            std::random_device{}()
        );
        std::uniform_real_distribution<float> d(
            -0.85f, 0.85f
        );
        for (int i = 0; i < 22; i++) {
            for (int j = 0; j < 18; j++) {
                w1.at(i).at(j) = d(rng);
            }
        }
        for (int j = 0; j < 18; j++) {
            b1.at(j) = d(rng) * 0.3f;
            w2.at(j) = d(rng);
        }
        b2 = -0.45f;
        fitness = 0.0f;
}
    void mutate(float rate = 0.25f) {
        static std::mt19937 rng(
            std::random_device{}()
        );
        std::normal_distribution<float> d(
            0.0f, rate
        );
        std::uniform_int_distribution<int> c(
            0, 99
        );
        for (int i = 0; i < 22; i++) {
            for (int j = 0; j < 18; j++) {
                if (c(rng) < 35) {
                    w1.at(i).at(j) += d(rng);
                }
            }
        }
        for (int j = 0; j < 18; j++) {
            if (c(rng) < 35) b1.at(j) += d(rng);
            if (c(rng) < 35) w2.at(j) += d(rng);
        }
        if (c(rng) < 25) b2 += d(rng) * 0.5f;
        fitness = 0.0f;
    }

    float evaluate(
        const std::array<float, 22>& in
    ) const {
        std::array<float, 18> h{};
        for (int j = 0; j < 18; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 22; i++) {
                s += in.at(i) * w1.at(i).at(j);
            }
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 18; j++) {
            out += h.at(j) * w2.at(j);
        }
        return out;
    }

    void trainStep(
        const std::array<float, 22>& in,
        float target,
        float lr = 0.05f
    ) {
        std::array<float, 18> h{};
        for (int j = 0; j < 18; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 22; i++) {
                s += in.at(i) * w1.at(i).at(j);
            }
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 18; j++) {
            out += h.at(j) * w2.at(j);
        }
        float err = target - out;
        b2 += lr * err;
        for (int j = 0; j < 18; j++) {
            float gH = err * w2.at(j) *
                (1.0f - h.at(j) * h.at(j));
            w2.at(j) += lr * err * h.at(j);
            b1.at(j) += lr * gH;
            for (int i = 0; i < 22; i++) {
                w1.at(i).at(j) += lr * gH * in.at(i);
            }
        }
    }
};
struct RayHit {
    float dist = 1.0f;
    int type = 0;
    CCPoint endPos{};
};

struct DeathMark {
    float x = 0.0f;
    float y = 0.0f;
    int count = 1;
    bool wasHolding = false;
};

static constexpr int NUM_RAYS = 12;
static constexpr float BASE_RAY_LEN = 350.0f;
static constexpr int POP_SIZE = 10;
static constexpr int MAP_BUCKETS = 4000;

static std::array<Brain, POP_SIZE> g_pop;
static std::array<float, MAP_BUCKETS> g_mem{};
static std::vector<DeathMark> g_deathMarks;

static std::array<float, 15> g_trailX{};
static std::array<float, 15> g_trailY{};
static std::array<float, 15> g_trailPct{};
static std::array<bool, 15> g_trailHold{};
static int g_trailHead = 0;
static int g_trailCount = 0;

static int g_idx = 0;
static int g_gen = 1;
static int g_stagnantGens = 0;
static int g_currentLevelId = -1;
static float g_bestFitness = 0.0f;
static float g_bestPercent = 0.0f;
static float g_lastDeathPct = 0.0f;
static float g_startX = 0.0f;
static int g_clicksThisRun = 0;

static bool g_init = false;
static bool g_aiOn = true;
static bool g_linesOn = true;
static bool g_turboOn = false;
static bool g_assistOn = true;
static bool g_pendingReset = false;
static float g_speedScale = 1.0f;
static bool g_hold = false;
static int g_holdFrames = 0;
static bool g_humanHolding = false;

static CCLabelBMFont* g_label = nullptr;
static CCDrawNode* g_radar = nullptr;
static int getBucket(float x) {
    int b = static_cast<int>(x / 15.0f);
    if (b < 0) return 0;
    if (b >= MAP_BUCKETS) return MAP_BUCKETS - 1;
    return b;
}

static auto getBrainPath(int lvlId) {
    auto dir = Mod::get()->getSaveDir();
    auto name = fmt::format(
        "brain_v7_lvl_{}.bin", lvlId
    );
    return (dir / name).string();
}

static void saveAllMemory(const Brain& best) {
    if (g_currentLevelId < 0) return;
    std::ofstream out(
        getBrainPath(g_currentLevelId),
        std::ios::binary
    );
    if (!out.is_open()) return;
    out.write((char*)&best, sizeof(Brain));
    out.write((char*)&g_bestFitness, 4);
    out.write((char*)&g_bestPercent, 4);
    out.write((char*)&g_lastDeathPct, 4);
    out.write((char*)&g_gen, 4);
    out.write(
        (char*)g_mem.data(),
        sizeof(float) * MAP_BUCKETS
    );
    int mc = (int)g_deathMarks.size();
    out.write((char*)&mc, 4);
    if (mc > 0) {
        out.write(
            (char*)g_deathMarks.data(),
            sizeof(DeathMark) * mc
        );
    }
}

static bool loadAllMemory(
    Brain& outB, int lvlId
) {
    std::ifstream in(
        getBrainPath(lvlId),
        std::ios::binary
    );
    if (!in.is_open()) return false;
    Brain tb;
    float tf = 0, tp = 0, tdp = 0;
    int tg = 1, mc = 0;
    in.read((char*)&tb, sizeof(Brain));
    in.read((char*)&tf, 4);
    in.read((char*)&tp, 4);
    in.read((char*)&tdp, 4);
    in.read((char*)&tg, 4);
    in.read(
        (char*)g_mem.data(),
        sizeof(float) * MAP_BUCKETS
    );
    in.read((char*)&mc, 4);
    if (in.good() && tg >= 1 &&
        mc >= 0 && mc < 5000) {
        outB = tb;
        g_bestFitness = tf;
        g_bestPercent = tp;
        g_lastDeathPct = tdp;
        g_gen = tg;
        g_deathMarks.resize(mc);
        if (mc > 0) {
            in.read(
                (char*)g_deathMarks.data(),
                sizeof(DeathMark) * mc
            );
        }
        return true;
    }
    return false;
}

static void initPop(
    int lvlId, bool fresh = false
) {
    g_currentLevelId = lvlId;
    g_mem.fill(0.0f);
    g_deathMarks.clear();
    Brain loaded;
    if (!fresh && loadAllMemory(loaded, lvlId)) {
        g_pop.at(0) = loaded;
        for (int i = 1; i < POP_SIZE; i++) {
            g_pop.at(i) = loaded;
            g_pop.at(i).mutate(
                (i < 5) ? 0.14f : 0.35f
            );
        }
    } else {
        for (int i = 0; i < POP_SIZE; i++) {
            g_pop.at(i).randomize();
        }
        g_gen = 1;
        g_bestFitness = 0.0f;
        g_bestPercent = 0.0f;
        g_lastDeathPct = 0.0f;
    }
    g_idx = 0;
    g_stagnantGens = 0;
    g_clicksThisRun = 0;
    g_trailCount = 0;
    g_trailHead = 0;
    g_init = true;
}

static void evolvePop() {
    std::sort(
        g_pop.begin(), g_pop.end(),
        [](const Brain& a, const Brain& b) {
            return a.fitness > b.fitness;
        }
    );
    Brain b1 = g_pop.at(0);
    Brain b2 = g_pop.at(1);
    g_pop.at(0) = b1;
    g_pop.at(1) = b2;

    float bst = (g_stagnantGens >= 2)
        ? 1.75f : 1.0f;
    for (int i = 2; i < POP_SIZE; i++) {
        if (i == POP_SIZE - 1 &&
            g_stagnantGens >= 3) {
            g_pop.at(i).randomize();
        } else {
            g_pop.at(i) =
                (i % 2 == 0) ? b1 : b2;
            float r = (i < 5) ? 0.15f : 0.42f;
            g_pop.at(i).mutate(r * bst);
        }
    }
    g_gen++;
    g_stagnantGens++;
    g_idx = 0;
}
class $modify(
    AIBaseGameLayer, GJBaseGameLayer
) {
    void handleButton(
        bool down, int btn, bool isP1
    ) {
        GJBaseGameLayer::handleButton(
            down, btn, isP1
        );
        if (isP1 && btn == 1 && !g_aiOn) {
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
        if (!m_player1 || m_player1->m_isDead
            || !g_init) return;

        CCPoint pPos = m_player1->getPosition();
        float curPct = 0.0f;
        if (auto* pl = PlayLayer::get()) {
            curPct = pl->getCurrentPercent();
        }

        if (pPos.x > 15.0f) {
            g_trailX.at(g_trailHead) = pPos.x;
            g_trailY.at(g_trailHead) = pPos.y;
            g_trailPct.at(g_trailHead) = curPct;
            g_trailHold.at(g_trailHead) = g_hold;
            g_trailHead = (g_trailHead + 1) % 15;
            if (g_trailCount < 15) g_trailCount++;

            int b = getBucket(pPos.x);
            bool act = g_aiOn
                ? g_hold : g_humanHolding;
            float dl = act ? 0.02f : -0.01f;
            g_mem.at(b) = std::clamp(
                g_mem.at(b) + dl, -1.0f, 1.0f
            );
        }

        float spd = std::max(
            (float)m_player1->m_playerSpeed,
            0.7f
        );
        float rayLen = BASE_RAY_LEN * spd;

        std::array<float, NUM_RAYS> angs = {
            -1.40f, -1.10f, -0.80f, -0.55f,
            -0.32f, -0.12f,  0.05f,  0.25f,
             0.48f,  0.75f,  1.05f,  1.35f
        };

        float gY = 105.0f;
        std::array<RayHit, NUM_RAYS> rays{};
        for (int r = 0; r < NUM_RAYS; r++) {
            float a = angs.at(r);
            float sA = std::sin(a);
            float cA = std::cos(a);
            rays.at(r).dist = 1.0f;
            rays.at(r).type = 0;
            rays.at(r).endPos = ccp(
                pPos.x + cA * rayLen,
                pPos.y + sA * rayLen
            );

            if (sA < -0.10f && pPos.y > gY) {
                float dG = (gY - pPos.y) / sA;
                if (dG > 0.0f && dG < rayLen) {
                    rays.at(r).dist = dG / rayLen;
                    rays.at(r).type = 1;
                    rays.at(r).endPos = ccp(
                        pPos.x + cA * dG, gY
                    );
                }
            }
        }

        bool orbNear = false;
        bool dangerNear = false;
        int wallsUp = 0, wallsDown = 0;
        int spikes = 0;
        float fSpike = 999999.0f;
        float lSpike = -1.0f;

        if (m_objects) {
            for (auto* obj :
                CCArrayExt<GameObject*>(m_objects)
            ) {
                if (!obj) continue;
                CCPoint oP = obj->getPosition();
                float dx = oP.x - pPos.x;
                if (dx < -15.0f || dx > rayLen)
                    continue;
                float dy = oP.y - pPos.y;
                if (std::abs(dy) > rayLen)
                    continue;

                auto t = obj->m_objectType;
                int cat = 0;
                if (t == GameObjectType::Hazard) {
                    cat = 2;
                    if (dx > 0.0f && dx < rayLen &&
                        std::abs(dy) < 65.0f) {
                        spikes++;
                        if (oP.x < fSpike)
                            fSpike = oP.x;
                        if (oP.x > lSpike)
                            lSpike = oP.x;
                    }
                } else if (
                    t == GameObjectType::Solid
                ) {
                    if (dx > 0.0f && dy > -8.0f &&
                        dy < 85.0f) {
                        cat = 2;
                        wallsUp++;
                    } else {
                        cat = 1;
                        if (dx > 0.0f && dy <= -8.0f
                            && dy > -140.0f) {
                            wallsDown++;
                        }
                    }
                } else if (
                    t == GameObjectType::YellowJumpRing ||
                    t == GameObjectType::PinkJumpRing ||
                    t == GameObjectType::RedJumpRing ||
                    t == GameObjectType::GravityRing ||
                    t == GameObjectType::DropRing ||
                    t == GameObjectType::DashRing ||
                    t == GameObjectType::YellowJumpPad ||
                    t == GameObjectType::PinkJumpPad ||
                    t == GameObjectType::RedJumpPad ||
                    t == GameObjectType::GravityPad
                ) {
                    cat = 3;
                }
                if (cat == 0) continue;

                float d = std::sqrt(
                    dx * dx + dy * dy
                );
                if (d > rayLen || d < 1.0f) continue;

                if (cat == 2 && dx > 10.0f &&
                    dx < (115.0f * spd) &&
                    std::abs(dy) < 28.0f) {
                    dangerNear = true;
                }
                if (cat == 3 && d < 88.0f &&
                    t != GameObjectType::YellowJumpPad &&
                    t != GameObjectType::PinkJumpPad &&
                    t != GameObjectType::RedJumpPad &&
                    t != GameObjectType::GravityPad) {
                    orbNear = true;
                }

                float hW = std::max(
                    obj->getObjectRect().size.width
                    * 0.5f, 16.0f
                );
                float oAng = std::atan2(dy, dx);

                for (int r = 0; r < NUM_RAYS; r++) {
                    float tol = hW / std::max(d, 20.0f);
                    if (std::abs(oAng - angs.at(r))
                        <= tol) {
                        float nd = d / rayLen;
                        if (nd < rays.at(r).dist) {
                            rays.at(r).dist = nd;
                            rays.at(r).type = cat;
                            rays.at(r).endPos = ccp(
                                pPos.x +
                                std::cos(angs.at(r)) * d,
                                pPos.y +
                                std::sin(angs.at(r)) * d
                            );
                        }
                    }
                }
            }
}
        float cSev = 0.0f;
        if (spikes > 0 && fSpike < 999999.0f) {
            float d1 = std::max(
                0.0f, fSpike - pPos.x
            );
            float gw = std::max(
                30.0f, (lSpike - fSpike) + 30.0f
            );
            cSev = (1.0f - std::min(
                d1 / rayLen, 1.0f
            )) * std::min(gw / 90.0f, 1.5f);
        }

        float dAlert = 0.0f;
        int nDeaths = 0;
        bool dHold = false;
        for (const auto& dm : g_deathMarks) {
            float dD = dm.x - pPos.x;
            if (dD > 0.0f &&
                dD < (185.0f * spd)) {
                float al = 1.0f -
                    (dD / (185.0f * spd));
                if (al > dAlert) {
                    dAlert = al;
                    nDeaths = dm.count;
                    dHold = dm.wasHolding;
                }
            }
        }

        if (g_radar) {
            g_radar->clear();
            if (g_linesOn) {
                for (int r = 0; r < NUM_RAYS; r++) {
                    ccColor4F col = {
                        0.7f, 0.7f, 0.7f, 0.22f
                    };
                    if (rays.at(r).type == 1)
                        col = {0.1f, 1.0f, 0.2f, 0.78f};
                    else if (rays.at(r).type == 2)
                        col = {1.0f, 0.15f, 0.15f, 0.95f};
                    else if (rays.at(r).type == 3)
                        col = {1.0f, 0.9f, 0.1f, 0.95f};
                    g_radar->drawSegment(
                        pPos, rays.at(r).endPos,
                        1.4f, col
                    );
                }
                ccColor4F dc = {
                    1.0f, 0.0f, 0.85f, 0.95f
                };
                for (const auto& dm : g_deathMarks) {
                    if (std::abs(dm.x - pPos.x)
                        < 480.0f) {
                        g_radar->drawSegment(
                            ccp(dm.x - 13, dm.y - 13),
                            ccp(dm.x + 13, dm.y + 13),
                            2.2f, dc
                        );
                        g_radar->drawSegment(
                            ccp(dm.x - 13, dm.y + 13),
                            ccp(dm.x + 13, dm.y - 13),
                            2.2f, dc
                        );
                    }
                }
            }
        }

        float mode = 0.0f;
        bool tap = true;
        if (m_player1->m_isShip) {
            mode = 1.0f; tap = false;
        } else if (m_player1->m_isBall) {
            mode = 2.0f;
        } else if (m_player1->m_isBird) {
            mode = 3.0f;
        } else if (m_player1->m_isDart) {
            mode = 4.0f; tap = false;
        } else if (m_player1->m_isRobot) {
            mode = 5.0f; tap = false;
        } else if (m_player1->m_isSpider) {
            mode = 6.0f;
        } else if (m_player1->m_isSwing) {
            mode = 7.0f;
        }

        int cb = getBucket(pPos.x);
        float mBias = g_mem.at(cb);

        std::array<float, 22> in{};
        in.at(0) = (float)m_player1->m_yVelocity
            / 20.0f;
        in.at(1) = m_player1->m_isUpsideDown
            ? -1.0f : 1.0f;
        in.at(2) = m_player1->m_isOnGround
            ? 1.0f : 0.0f;
        in.at(3) = mode / 7.0f;
        in.at(4) = (g_aiOn ? g_hold
            : g_humanHolding) ? 1.0f : 0.0f;
        in.at(5) = spd / 2.0f;
        in.at(6) = dAlert;
        in.at(7) = std::min(
            wallsUp / 6.0f, 1.0f
        );
        in.at(8) = std::min(
            wallsDown / 6.0f, 1.0f
        );
        in.at(9) = cSev;

        for (int r = 0; r < NUM_RAYS; r++) {
            float px = 1.0f - rays.at(r).dist;
            if (rays.at(r).type == 2)
                in.at(10 + r) = -px;
            else if (rays.at(r).type == 1)
                in.at(10 + r) = px;
            else if (rays.at(r).type == 3)
                in.at(10 + r) = px * 1.5f;
            else
                in.at(10 + r) = 0.0f;
        }

        if (!g_aiOn) {
            float tg = g_humanHolding
                ? 0.90f : -0.50f;
            g_pop.at(0).trainStep(in, tg, 0.045f);
            if (g_label) {
                g_label->setString(
                    "IA [OFF] - Memorizando!"
                );
            }
            return;
        }

        float sc = g_pop.at(g_idx).evaluate(in)
            + (mBias * 0.45f);
        if (g_assistOn && dangerNear) sc += 0.48f;
        if (wallsUp >= 1 && wallsDown == 0 &&
            dangerNear) sc += 0.25f;
        if (wallsDown > wallsUp && !dangerNear)
            sc -= 0.25f;

        if (dAlert > 0.20f && nDeaths >= 1) {
            float thr = 0.42f - std::min(
                nDeaths * 0.05f, 0.25f
            );
            if (!dHold && dAlert > thr)
                sc += 0.48f;
            else if (dHold && dAlert < 0.68f)
                sc -= 0.48f;
        }
        bool press = sc > 0.16f;

        if (tap) {
            if (g_hold) {
                g_holdFrames++;
                if (g_holdFrames >= 1) {
                    this->handleButton(
                        false, 1, true
                    );
                    g_hold = false;
                    g_holdFrames = 0;
                }
            } else if (press && (
                m_player1->m_isOnGround ||
                m_player1->m_isBird ||
                m_player1->m_isSwing ||
                orbNear
            )) {
                this->handleButton(true, 1, true);
                g_hold = true;
                g_holdFrames = 0;
                g_clicksThisRun++;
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
            auto txt = fmt::format(
                "Gen:{} ({}/{}) | {:.0f}% "
                "(Rec:{:.0f}% | Morte:{:.0f}%)",
                g_gen, g_idx + 1, POP_SIZE,
                curPct, g_bestPercent,
                g_lastDeathPct
            );
            g_label->setString(txt.c_str());
        }
    }
};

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
                g_pop.at(i).mutate(
                    (i < 5) ? 0.12f : 0.30f
                );
            }
            g_idx = 0;
            saveAllMemory(g_pop.at(0));
        }
        if (g_radar)
            g_radar->setVisible(g_linesOn);
    }
    void onToggleLines(CCObject*) {
        g_linesOn = !g_linesOn;
        if (g_radar)
            g_radar->setVisible(g_linesOn);
    }
    void onToggleTurbo(CCObject*) {
        g_turboOn = !g_turboOn;
    }
    void onToggleSpeed(CCObject*) {
        g_speedScale = (g_speedScale < 1.5f)
            ? 2.0f : ((g_speedScale < 2.5f)
            ? 3.0f : 1.0f);
        CCDirector::sharedDirector()
            ->getScheduler()
            ->setTimeScale(g_speedScale);
    }
    void onToggleAssist(CCObject*) {
        g_assistOn = !g_assistOn;
    }
    void onResetAI(CCObject*) {
        initPop(g_currentLevelId, true);
        saveAllMemory(g_pop.at(0));
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();
        int lId = m_level
            ? m_level->m_levelID.value() : 0;
        if (!g_init || g_currentLevelId != lId)
            initPop(lId, false);
        g_startX = m_player1
            ? m_player1->getPositionX() : 0.0f;
        g_trailCount = 0; g_trailHead = 0;
        CCDirector::sharedDirector()
            ->getScheduler()
            ->setTimeScale(g_speedScale);

        g_radar = CCDrawNode::create();
        if (m_objectLayer)
            m_objectLayer->addChild(g_radar, 1000);
        else
            this->addChild(g_radar, 100);

        auto ws = CCDirector::sharedDirector()
            ->getWinSize();
        g_label = CCLabelBMFont::create(
            "Gen:1 (1/10) | 0% (Rec:0%)",
            "bigFont.fnt"
        );
        g_label->setScale(0.30f);
        g_label->setPosition({
            ws.width / 2, ws.height - 14.0f
        });
        g_label->setOpacity(210);
        this->addChild(g_label, 100);

        auto menu = CCMenu::create();
        menu->setPosition({0, 0});
        this->addChild(menu, 101);
        auto mk = [&](
            const char* t, float y,
            SEL_MenuHandler cb
        ) {
            auto l = CCLabelBMFont::create(
                t, "bigFont.fnt"
            );
            l->setScale(0.25f);
            auto b = CCMenuItemSpriteExtra::create(
                l, this, cb
            );
            b->setPosition({48.0f, y});
            menu->addChild(b);
        };
        mk("[IA ON/OFF]", ws.height - 13.0f,
           menu_selector(AIPlayLayer::onToggleAI));
        mk("[LINHAS]", ws.height - 26.0f,
           menu_selector(AIPlayLayer::onToggleLines));
        mk("[TURBO]", ws.height - 39.0f,
           menu_selector(AIPlayLayer::onToggleTurbo));
        mk("[1x/2x/3x]", ws.height - 52.0f,
           menu_selector(AIPlayLayer::onToggleSpeed));
        mk("[ASSIST]", ws.height - 65.0f,
           menu_selector(AIPlayLayer::onToggleAssist));
        mk("[RESET IA]", ws.height - 78.0f,
           menu_selector(AIPlayLayer::onResetAI));
    }

    void pauseGame(bool p0) {
        CCDirector::sharedDirector()
            ->getScheduler()->setTimeScale(1.0f);
        PlayLayer::pauseGame(p0);
    }
    void resume() {
        PlayLayer::resume();
        if (g_aiOn)
            CCDirector::sharedDirector()
