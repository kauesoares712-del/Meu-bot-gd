#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <array>
#include <cmath>
#include <random>

using namespace geode::prelude;

struct Brain {
    std::array<std::array<float, 8>, 10> w1{};
    std::array<float, 8> b1{};
    std::array<float, 8> w2{};
    float b2 = 0.2f;

    void randomize() {
        static std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 8; j++)
                w1[i][j] = dist(rng);
        for (int j = 0; j < 8; j++) {
            b1[j] = dist(rng);
            w2[j] = dist(rng);
        }
        b2 = dist(rng) + 0.2f;
    }

    void mutate(float rate = 0.35f) {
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

    bool decide(const std::array<float, 10>& inputs) {
        std::array<float, 8> hidden{};
        for (int j = 0; j < 8; j++) {
            float sum = b1[j];
            for (int i = 0; i < 10; i++) sum += inputs[i] * w1[i][j];
            hidden[j] = std::tanh(sum);
        }
        float out = b2;
        for (int j = 0; j < 8; j++) out += hidden[j] * w2[j];
        return out > 0.0f;
    }
};

static Brain g_bestBrain;
static Brain g_currentBrain;
static bool g_initialized = false;
static float g_bestDistance = 0.0f;
static int g_generation = 1;

class $modify(AIPlayLayer, PlayLayer) {
    struct Fields {
        bool isHolding = false;
        CCLabelBMFont* statusLabel = nullptr;
    };

    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();

        if (!g_initialized) {
            g_bestBrain.randomize();
            g_currentBrain = g_bestBrain;
            g_initialized = true;
        }

        auto winSize = CCDirector::sharedDirector()->getWinSize();
        m_fields->statusLabel = CCLabelBMFont::create("IA Gen: 1 | Rec: 0m | SOLTO", "bigFont.fnt");
        m_fields->statusLabel->setScale(0.35f);
        m_fields->statusLabel->setPosition({winSize.width / 2, winSize.height - 15.0f});
        m_fields->statusLabel->setOpacity(200);
        this->addChild(m_fields->statusLabel, 100);
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        if (m_fields->isHolding) {
            this->handleButton(false, 1, true);
            m_fields->isHolding = false;
        }
    }

    void update(float dt) {
        PlayLayer::update(dt);

        if (!m_player1 || m_player1->m_isDead) return;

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
        float minDist1 = 600.0f;
        float minDist2 = 600.0f;

        if (m_objects) {
            for (auto* gameObj : CCArrayExt<GameObject*>(m_objects)) {
                if (!gameObj) continue;

                auto type = gameObj->m_objectType;
                if (type != GameObjectType::Solid && type != GameObjectType::Hazard) continue;

                float dx = gameObj->getPositionX() - px;
                if (dx > -10.0f && dx < minDist2) {
                    float dy = gameObj->getPositionY() - py;
                    if (dx < minDist1) {
                        minDist2 = minDist1;
                        obs2_dx = obs1_dx;
                        obs2_dy = obs1_dy;

                        minDist1 = dx;
                        obs1_dx = dx / 600.0f;
                        obs1_dy = dy / 300.0f;
                    } else {
                        minDist2 = dx;
                        obs2_dx = dx / 600.0f;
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
            m_fields->isHolding ? 1.0f : 0.0f
        };

        bool shouldHold = g_currentBrain.decide(inputs);

        if (shouldHold && !m_fields->isHolding) {
            this->handleButton(true, 1, true);
            m_fields->isHolding = true;
        } else if (!shouldHold && m_fields->isHolding) {
            this->handleButton(false, 1, true);
            m_fields->isHolding = false;
        }

        if (m_fields->statusLabel) {
            auto text = fmt::format(
                "IA Gen: {} | Rec: {:.0f}m | {}",
                g_generation,
                g_bestDistance / 30.0f,
                m_fields->isHolding ? "PULANDO" : "SOLTO"
            );
            m_fields->statusLabel->setString(text.c_str());
        }
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);

        if (player == m_player1) {
            if (m_fields->isHolding) {
                this->handleButton(false, 1, true);
                m_fields->isHolding = false;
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
