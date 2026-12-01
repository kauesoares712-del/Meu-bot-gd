#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>

using namespace geode::prelude;

class $modify(BotPlayLayer, PlayLayer) {
    void update(float dt) {
        PlayLayer::update(dt);

        if (!m_player1 || m_player1->m_isDead) return;

        bool isShip = m_player1->m_isShip;
        bool isBall = m_player1->m_isBall;
        bool isUFO  = m_player1->m_isBird;
        bool isWave = m_player1->m_isDart;
        bool isRobot = m_player1->m_isRobot;
        bool isSpider = m_player1->m_isSpider;
        bool isSwing = m_player1->m_isSwing;

        float playerX = m_player1->getPositionX();
        float playerY = m_player1->getPositionY();
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        PlayLayer::destroyPlayer(player, object);
        
        if (player == m_player1) {
            float distanciaAlcancada = m_player1->getPositionX();
        }
    }
};
