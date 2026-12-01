#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <array>
#include <cmath>
#include <random>

using namespace geode::prelude;

struct Brain {
    std::array<std::array<float, 8>, 10> w1{};
    std::array<float, 8> b1{};
    std::array<float, 8> w2{};
    float b2 = 0.0f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 8; j++)
                w1[i][j] = dist(rng);
        for (int j = 0; j < 8; j++) {
            b1[j] = dist(rng);
            w2[j] = dist(rng);
        }
        b2 = dist(rng);
    }

    void mutate(float rate = 0.3f) {
        static std::mt19937 rng(std::random_device{}());
        std::normal_distribution<float> dist(0.0f, rate);
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 8; j++)
                if (rng() % 2 == 0) w1[i][j] += dist(rng);
        for (int j = 0; j < 8; j++) {
            if (rng() % 2 == 0) b1[j] += dist(rng);
            if (rng() % 2 == 0) w2[j] += dist(rng);
        }
        if (rng() % 2 == 0) b2 += dist(rng);
    }

    float evaluate(const std::array<float, 10>& inputs) {
        std::array<float, 8> hidden{};
        for (int j = 0; j < 8; j++) {
            float sum = b1[j];
            for (int i = 0; i < 10; i++) sum += inputs[i] * w1[i][j];
            hidden[j] = std::tanh(sum);
        }
        float out = b2;
        for (int j = 0; j < 8; j++) out += hidden[j] * w2[j];
        return out;
    }
};

static Brain g_bestBrain;
static Brain g_currentBrain;
static bool g_initialized = false;
static bool g_aiEnabled = true;
static float g_bestDistance = 0.0f;
static int g_generation = 1;
static bool g_isHolding = false;
static CCLabelBMFont* g_statusLabel = nullptr;

class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void update(float dt) {
        GJBaseGameLayer::update(dt);

        if (!g_aiEnabled || !m_player1 || m_player1->m_isDead) return;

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

        float obs1_dx = 1.0f, obs1_dy = 0.0f;
        float obs2_dx = 1.0f, obs2_dy = 0.0f;
        float minDist1 = 500.0f;
        float minDist2 = 500.0f;
        bool dangerClose = false;

        if (m_objects) {
            for (auto* gameObj : CCArrayExt<GameObject*>(m_objects)) {
                if (!gameObj) continue;

                auto type = gameObj->m_objectType;
                if (type != GameObjectType::Solid && type != GameObjectType::Hazard) continue;

                float dx = gameObj->getPositionX() - px;
                if (dx > 0.0f && dx < minDist2) {
                    float dy = gameObj->getPositionY() - py;

                    // Detecta perigo imediato na mesma altura do jogador
                    if (dx < 140.0f && std::abs(dy) < 45.0f) {
                        dangerClose = true;
                    }

                    if (dx < minDist1) {
                        minDist2 = minDist1;
                        obs2_dx = obs1_dx;
                        obs2_dy = obs1_dy;

                        minDist1 = dx;
                        obs1_dx = dx / 500.0f;
                        obs1_dy = dy / 300.0f;
                    } else {
                        minDist2 = dx;
                        obs2_dx = dx / 500.0f;
                        obs2_dy = dy / 300.0f;
                    }
                }
            }
        }

        std::array<float, 10> inputs = {
            py / 400.0f,
            static_cast<float>(m_player1->m_yVelocity) / 20.0f,
            m_player1->m_isUpsideDown ? -1.0f : 1.0f,
            m_player1->m_isOnGround ? 1.0f : 0.0f,
            mode / 7.0f,
            obs1_dx,
            obs1_dy,
            obs2_dx,
            obs2_dy,
            g_isHolding ? 1.0f : 0.0f
        };

        // Combina a decisão da Rede Neural com o reflexo inicial para agir já na Gen 1
        float decisionScore = g_currentBrain.evaluate(inputs) + (dangerClose ? 0.6f : -0.1f);
        bool shouldHold = decisionScore > 0.0f;

        if (shouldHold && !g_isHolding) {
            this->handleButton(true, 1, true);
            g_isHolding = true;
        } else if (!shouldHold && g_isHolding) {
            this->handleButton(false, 1, true);
            g_isHolding = false;
        }

        if (g_statusLabel) {
            auto text = fmt::format(
                "IA [ON] Gen: {} | Rec: {:.0f}m | {}",
                g_generation,
                g_bestDistance / 30.0f,
                g_isHolding ? "PULANDO" : "SOLTO"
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
            g_statusLabel->setString(g_aiEnabled ? "IA [ON] Iniciando..." : "IA [OFF] Modo Manual");
        }
    }

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();

        if (!g_initialized) {
            g_bestBrain.randomize();
            g_currentBrain = g_bestBrain;
            g_initialized = true;
        }

        auto winSize = CCDirector::sharedDirector()->getWinSize();

        g_statusLabel = CCLabelBMFont::create("IA [ON] Gen: 1 | Rec: 0m", "bigFont.fnt");
        g_statusLabel->setScale(0.35f);
        g_statusLabel->setPosition({winSize.width / 2, winSize.height - 15.0f});
        g_statusLabel->setOpacity(200);
        this->addChild(g_statusLabel, 100);

        // Cria botão clicável no canto superior esquerdo para ligar/desligar a IA
        auto btnLabel = CCLabelBMFont::create("[IA ON/OFF]", "bigFont.fnt");
        btnLabel->setScale(0.35f);
        auto toggleBtn = CCMenuItemSpriteExtra::create(
            btnLabel, this, menu_selector(AIPlayLayer::onToggleAI)
        );
        auto menu = CCMenu::createWithItem(toggleBtn);
        menu->setPosition({55.0f, winSize.height - 18.0f});
        this->addChild(menu, 101);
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

        if (player == m_player1 && g_aiEnabled) {
            if (g_isHolding) {
                this->handleButton(false, 1, true);
                g_isHolding = false;
            }
            float dist = m_player1->getPositionX();
            if (dist > g_bestDistance) {
                g_bestDistance = dist;
                g_bestBrain = g_currentBrain;
            }
            g_generation++;
            g_currentBrain = g_bestBrain;
            g_currentBrain.mutate(0.35f);
        }
    }
};
