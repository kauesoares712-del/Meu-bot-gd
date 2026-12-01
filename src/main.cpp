#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <cmath>
#include <random>
#include <algorithm>

using namespace geode::prelude;

struct Brain {
    std::array<std::array<float, 16>, 14> w1{};
    std::array<float, 16> b1{};
    std::array<float, 16> w2{};
    float b2 = -0.2f;
    float fitness = 0.0f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int i = 0; i < 14; i++)
            for (int j = 0; j < 16; j++)
                w1.at(i).at(j) = dist(rng);
        for (int j = 0; j < 16; j++) {
            b1.at(j) = dist(rng);
            w2.at(j) = dist(rng);
        }
        b2 = -0.2f;
        fitness = 0.0f;
    }

    void mutate(float rate = 0.35f) {
        static std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, rate);
        std::uniform_int_distribution<int> chance(0, 99);
        for (int i = 0; i < 14; i++)
            for (int j = 0; j < 16; j++)
                if (chance(rng) < 30) w1.at(i).at(j) += dist(rng);
        for (int j = 0; j < 16; j++) {
            if (chance(rng) < 30) b1.at(j) += dist(rng);
            if (chance(rng) < 30) w2.at(j) += dist(rng);
        }
        if (chance(rng) < 30) b2 += dist(rng);
        fitness = 0.0f;
    }

    float evaluate(const std::array<float, 14>& in) const {
        std::array<float, 16> h{};
        for (int j = 0; j < 16; j++) {
            float s = b1.at(j);
            for (int i = 0; i < 14; i++) s += in.at(i) * w1.at(i).at(j);
            h.at(j) = std::tanh(s);
        }
        float out = b2;
        for (int j = 0; j < 16; j++) out += h.at(j) * w2.at(j);
        return out;
    }
};

struct RayHit {
    float dist = 1.0f;
    int type = 0;
    CCPoint endPos{};
};

static constexpr int NUM_RAYS = 9;
static constexpr float RAY_LEN = 260.0f;
static constexpr int POP_SIZE = 10;

static std::array<Brain, POP_SIZE> g_pop;
static int g_idx = 0;
static int g_gen = 1;
static float g_bestDist = 0.0f;
static bool g_init = false;
static bool g_aiOn = true;
static bool g_linesOn = true;
static bool g_hold = false;
static int g_holdFrames = 0;

static CCLabelBMFont* g_label = nullptr;
static CCDrawNode* g_radar = nullptr;

static void initPop() {
    for (int i = 0; i < POP_SIZE; i++) g_pop.at(i).randomize();
    g_idx = 0;
    g_gen = 1;
    g_bestDist = 0.0f;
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
    for (int i = 2; i < POP_SIZE; i++) {
        g_pop.at(i) = (i % 2 == 0) ? b1 : b2;
        g_pop.at(i).mutate((i < 6) ? 0.25f : 0.60f);
    }
    g_gen++;
    g_idx = 0;
}
class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void update(float dt) {
        GJBaseGameLayer::update(dt);
        if (!g_aiOn || !m_player1 || m_player1->m_isDead || !g_init) return;

        CCPoint pPos = m_player1->getPosition();
        std::array<float, NUM_RAYS> angs = {
            -1.05f, -0.75f, -0.45f, -0.20f, 0.0f, 0.20f, 0.45f, 0.75f, 1.05f
        };

        std::array<RayHit, NUM_RAYS> rays{};
        for (int r = 0; r < NUM_RAYS; r++) {
            float a = angs.at(r);
            rays.at(r).dist = 1.0f;
            rays.at(r).type = 0;
            rays.at(r).endPos = ccp(pPos.x + std::cos(a) * RAY_LEN, pPos.y + std::sin(a) * RAY_LEN);
        }

        if (m_objects) {
            for (auto* obj : CCArrayExt<GameObject*>(m_objects)) {
                if (!obj) continue;
                CCPoint oPos = obj->getPosition();
                float dx = oPos.x - pPos.x;
                if (dx < -10.0f || dx > RAY_LEN) continue;
                float dy = oPos.y - pPos.y;
                if (std::abs(dy) > RAY_LEN) continue;

                auto t = obj->m_objectType;
                int cat = 0;
                if (t == GameObjectType::Hazard) cat = 2;
                else if (t == GameObjectType::Solid) cat = 1;
                else if (
                    t == GameObjectType::YellowJumpRing || t == GameObjectType::PinkJumpRing ||
                    t == GameObjectType::RedJumpRing || t == GameObjectType::GravityRing ||
                    t == GameObjectType::DropRing
                ) cat = 3;
                if (cat == 0) continue;

                float d = std::sqrt(dx * dx + dy * dy);
                if (d > RAY_LEN || d < 1.0f) continue;
                float oAng = std::atan2(dy, dx);

                for (int r = 0; r < NUM_RAYS; r++) {
                    float tol = 18.0f / std::max(d, 25.0f);
                    if (std::abs(oAng - angs.at(r)) <= tol) {
                        float nd = d / RAY_LEN;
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
                    ccColor4F col = {0.7f, 0.7f, 0.7f, 0.25f};
                    if (rays.at(r).type == 1) col = {0.1f, 1.0f, 0.2f, 0.75f};
                    else if (rays.at(r).type == 2) col = {1.0f, 0.15f, 0.15f, 0.90f};
                    else if (rays.at(r).type == 3) col = {1.0f, 0.9f, 0.1f, 0.85f};
                    g_radar->drawSegment(pPos, rays.at(r).endPos, 1.2f, col);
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

        std::array<float, 14> in{};
        in.at(0) = static_cast<float>(m_player1->m_yVelocity) / 20.0f;
        in.at(1) = m_player1->m_isUpsideDown ? -1.0f : 1.0f;
        in.at(2) = m_player1->m_isOnGround ? 1.0f : 0.0f;
        in.at(3) = mode / 7.0f;
        in.at(4) = g_hold ? 1.0f : 0.0f;

        for (int r = 0; r < NUM_RAYS; r++) {
            float prox = 1.0f - rays.at(r).dist;
            if (rays.at(r).type == 2) in.at(5 + r) = -prox;
            else if (rays.at(r).type == 1) in.at(5 + r) = prox;
            else if (rays.at(r).type == 3) in.at(5 + r) = prox * 1.5f;
            else in.at(5 + r) = 0.0f;
        }

        bool press = g_pop.at(g_idx).evaluate(in) > 0.15f;

        if (tapMode) {
            if (g_hold) {
                g_holdFrames++;
                if (g_holdFrames >= 4) {
                    this->handleButton(false, 1, true);
                    g_hold = false;
                    g_holdFrames = 0;
                }
            } else if (press && (m_player1->m_isOnGround || m_player1->m_isBird || m_player1->m_isSwing)) {
                this->handleButton(true, 1, true);
                g_hold = true;
                g_holdFrames = 0;
            }
        } else {
            if (press && !g_hold) {
                this->handleButton(true, 1, true);
                g_hold = true;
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

    void onResetAI(CCObject*) {
        initPop();
        if (g_label) g_label->setString("IA Resetada! Gen: 1");
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();
        if (!g_init) initPop();

        g_radar = CCDrawNode::create();
        if (m_objectLayer) m_objectLayer->addChild(g_radar, 1000);
        else this->addChild(g_radar, 100);

        auto ws = CCDirector::sharedDirector()->getWinSize();
        g_label = CCLabelBMFont::create("Gen:1 (1/10) | Rec:0m", "bigFont.fnt");
        g_label->setScale(0.35f);
        g_label->setPosition({ws.width / 2, ws.height - 15.0f});
        g_label->setOpacity(200);
        this->addChild(g_label, 100);

        auto menu = CCMenu::create();
        menu->setPosition({0, 0});
        this->addChild(menu, 101);

        auto b1 = CCLabelBMFont::create("[IA ON/OFF]", "bigFont.fnt");
        b1->setScale(0.30f);
        auto tBtn = CCMenuItemSpriteExtra::create(b1, this, menu_selector(AIPlayLayer::onToggleAI));
        tBtn->setPosition({52.0f, ws.height - 16.0f});
        menu->addChild(tBtn);

        auto b2 = CCLabelBMFont::create("[LINHAS]", "bigFont.fnt");
        b2->setScale(0.30f);
        auto lBtn = CCMenuItemSpriteExtra::create(b2, this, menu_selector(AIPlayLayer::onToggleLines));
        lBtn->setPosition({52.0f, ws.height - 32.0f});
        menu->addChild(lBtn);

        auto b3 = CCLabelBMFont::create("[RESET IA]", "bigFont.fnt");
        b3->setScale(0.30f);
        auto rBtn = CCMenuItemSpriteExtra::create(b3, this, menu_selector(AIPlayLayer::onResetAI));
        rBtn->setPosition({52.0f, ws.height - 48.0f});
        menu->addChild(rBtn);
    }

    void onQuit() {
        g_label = nullptr;
        g_radar = nullptr;
        g_hold = false;
        PlayLayer::onQuit();
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
        g_holdFrames = 0;
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        if (player == m_player1 && g_aiOn && g_init) {
            if (g_hold) { this->handleButton(false, 1, true); g_hold = false; }
            g_holdFrames = 0;

            float d = m_player1->getPositionX();
            g_pop.at(g_idx).fitness = d;
            if (d > g_bestDist) g_bestDist = d;

            g_idx++;
            if (g_idx >= POP_SIZE) evolvePop();
        }
    }
};
