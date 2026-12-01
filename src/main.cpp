#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <cmath>
#include <random>
#include <algorithm>

using namespace geode::prelude;

// Rede Neural com 12 entradas -> 12 neurônios ocultos -> 1 saída
struct Brain {
    std::array<std::array<float, 12>, 12> w1{};
    std::array<float, 12> b1{};
    std::array<float, 12> w2{};
    float b2 = 0.0f;
    float fitness = 0.0f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++)
                w1.at(i).at(j) = dist(rng);
        for (int j = 0; j < 12; j++) {
            b1.at(j) = dist(rng);
            w2.at(j) = dist(rng);
        }
        b2 = dist(rng);
        fitness = 0.0f;
    }

    void mutate(float rate = 0.45f) {
        static std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, rate);
        std::uniform_int_distribution<int> chance(0, 99);
        for (int i = 0; i < 12; i++) {
            for (int j = 0; j < 12; j++) {
                if (chance(rng) < 35) w1.at(i).at(j) += dist(rng);
            }
        }
        for (int j = 0; j < 12; j++) {
            if (chance(rng) < 35) b1.at(j) += dist(rng);
            if (chance(rng) < 35) w2.at(j) += dist(rng);
        }
        if (chance(rng) < 35) b2 += dist(rng);
        fitness = 0.0f;
    }

    bool decide(const std::array<float, 12>& inputs) const {
        std::array<float, 12> hidden{};
        for (int j = 0; j < 12; j++) {
            float sum = b1.at(j);
            for (int i = 0; i < 12; i++) sum += inputs.at(i) * w1.at(i).at(j);
            hidden.at(j) = std::tanh(sum);
        }
        float out = b2;
        for (int j = 0; j < 12; j++) out += hidden.at(j) * w2.at(j);
        return out > 0.0f;
    }
};

static constexpr int POP_SIZE = 10;
static std::array<Brain, POP_SIZE> g_population;
static int g_currentIndex = 0;
static int g_generation = 1;
static float g_allTimeBest = 0.0f;
static bool g_initialized = false;
static bool g_aiEnabled = true;
static bool g_isHolding = false;
static CCLabelBMFont* g_statusLabel = nullptr;

static void initPopulation() {
    for (int i = 0; i < POP_SIZE; i++) {
        g_population.at(i).randomize();
    }
    g_currentIndex = 0;
    g_generation = 1;
    g_allTimeBest = 0.0f;
    g_initialized = true;
}

static void evolvePopulation() {
    std::sort(g_population.begin(), g_population.end(), [](const Brain& a, const Brain& b) {
        return a.fitness > b.fitness;
    });

    Brain best1 = g_population.at(0);
    Brain best2 = g_population.at(1);

    g_population.at(0) = best1;
    g_population.at(1) = best2;

    for (int i = 2; i < POP_SIZE; i++) {
        g_population.at(i) = (i % 2 == 0) ? best1 : best2;
        float mutationRate = (i < 6) ? 0.30f : 0.75f;
        g_population.at(i).mutate(mutationRate);
    }

    g_generation++;
    g_currentIndex = 0;
}

class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void update(float dt) {
        GJBaseGameLayer::update(dt);

        if (!g_aiEnabled || !m_player1 || m_player1->m_isDead || !g_initialized) return;

        float px = m_player1->getPositionX();
        float py = m_player1->getPositionY();

        float mode = 0.0f;
        if (m_player1->m_isShip) mode = 1.0f;
        else if (m_player1->m_isBall) mode = 2.0f;
        else if (m_player1->m_isBird) mode = 3.0f;
        else if (m_player1->m_isDart) mode = 4.0f;
        else if (m_player1->m_isRobot) mode = 5.0f;
        else if (m_player1->m_isSpider) mode = 6.0f;
        else if (m_player1->m_isSwing) mode = 7.0f;

        float haz_dx = 1.0f, haz_dy = 0.0f;
        float sol_dx = 1.0f, sol_dy = 0.0f;
        float orb_dx = 1.0f, orb_dy = 0.0f;

        float minHaz = 450.0f;
        float minSol = 450.0f;
        float minOrb = 350.0f;

        if (m_objects) {
            for (auto* gameObj : CCArrayExt<GameObject*>(m_objects)) {
                if (!gameObj) continue;

                float dx = gameObj->getPositionX() - px;
                if (dx < -15.0f || dx > 450.0f) continue;

                float dy = gameObj->getPositionY() - py;
                auto type = gameObj->m_objectType;

                if (type == GameObjectType::Hazard) {
                    if (dx < minHaz) {
                        minHaz = dx;
                        haz_dx = dx / 450.0f;
                        haz_dy = dy / 250.0f;
                    }
                } else if (type == GameObjectType::Solid) {
                    if (dy > -35.0f && dx < minSol) {
                        minSol = dx;
                        sol_dx = dx / 450.0f;
                        sol_dy = dy / 250.0f;
                    }
                } else if (
                    type == GameObjectType::YellowJumpRing ||
                    type == GameObjectType::PinkJumpRing ||
                    type == GameObjectType::RedJumpRing ||
                    type == GameObjectType::GravityRing ||
                    type == GameObjectType::DropRing
                ) {
                    if (dx < minOrb) {
                        minOrb = dx;
                        orb_dx = dx / 350.0f;
                        orb_dy = dy / 250.0f;
                    }
                }
            }
        }

        std::array<float, 12> inputs = {
            py / 400.0f,
            static_cast<float>(m_player1->m_yVelocity) / 20.0f,
            m_player1->m_isUpsideDown ? -1.0f : 1.0f,
            m_player1->m_isOnGround ? 1.0f : 0.0f,
            mode / 7.0f,
            haz_dx,
            haz_dy,
            sol_dx,
            sol_dy,
            orb_dx,
            orb_dy,
            g_isHolding ? 1.0f : 0.0f
        };

        bool shouldHold = g_population.at(g_currentIndex).decide(inputs);

        if (shouldHold && !g_isHolding) {
            this->handleButton(true, 1, true);
            g_isHolding = true;
        } else if (!shouldHold && g_isHolding) {
            this->handleButton(false, 1, true);
            g_isHolding = false;
        }

        if (g_statusLabel) {
            auto text = fmt::format(
                "Gen:{} ({}/{}) | Rec:{:.0f}m",
                g_generation,
                g_currentIndex + 1,
                POP_SIZE,
                g_allTimeBest / 30.0f
            );
            g_statusLabel->setString(text.c_str());
        }
    }
};

class $modify(AIPlayLayer, PlayLayer) {
    void onToggleAI(CCObject*) {
        g_aiEnabled = !g_aiEnabled;
        if (!g_aiEnabled && g_isHolding) {
            this->handleButton(false, 1, true);
            g_isHolding = false;
        }
        if (g_statusLabel) {
            g_statusLabel->setString(g_aiEnabled ? "IA [ON]" : "IA [OFF]");
        }
    }

    void onResetAI(CCObject*) {
        initPopulation();
        if (g_statusLabel) {
            g_statusLabel->setString("IA Resetada! Gen: 1");
        }
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();

        if (!g_initialized) {
            initPopulation();
        }

        auto winSize = CCDirector::sharedDirector()->getWinSize();

        g_statusLabel = CCLabelBMFont::create("Gen:1 (1/10) | Rec:0m", "bigFont.fnt");
        g_statusLabel->setScale(0.35f);
        g_statusLabel->setPosition({winSize.width / 2, winSize.height - 15.0f});
        g_statusLabel->setOpacity(200);
        this->addChild(g_statusLabel, 100);

        auto menu = CCMenu::create();
        menu->setPosition({0, 0});
        this->addChild(menu, 101);

        auto btnLabel = CCLabelBMFont::create("[IA ON/OFF]", "bigFont.fnt");
        btnLabel->setScale(0.32f);
        auto toggleBtn = CCMenuItemSpriteExtra::create(
            btnLabel, this, menu_selector(AIPlayLayer::onToggleAI)
        );
        toggleBtn->setPosition({55.0f, winSize.height - 18.0f});
        menu->addChild(toggleBtn);

        auto resetLabel = CCLabelBMFont::create("[RESET IA]", "bigFont.fnt");
        resetLabel->setScale(0.32f);
        auto resetBtn = CCMenuItemSpriteExtra::create(
            resetLabel, this, menu_selector(AIPlayLayer::onResetAI)
        );
        resetBtn->setPosition({55.0f, winSize.height - 36.0f});
        menu->addChild(resetBtn);
    }

    void onQuit() {
        g_statusLabel = nullptr;
        g_isHolding = false;
        PlayLayer::onQuit();
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        if (g_isHolding) {
            this->handleButton(false, 1, true);
            g_isHolding = false;
        }
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);

        if (player == m_player1 && g_aiEnabled && g_initialized) {
            if (g_isHolding) {
                this->handleButton(false, 1, true);
                g_isHolding = false;
            }

            float dist = m_player1->getPositionX();
            g_population.at(g_currentIndex).fitness = dist;

            if (dist > g_allTimeBest) {
                g_allTimeBest = dist;
            }

            g_currentIndex++;
            if (g_currentIndex >= POP_SIZE) {
                evolvePopulation();
            }
        }
    }
};
