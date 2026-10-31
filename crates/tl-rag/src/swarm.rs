//! Децентрализованный P2P рой узлов (Swarm Registry & Node Protocol).
//!
//! Позволяет множеству инстансов tinyllm на разных машинах (ноутбук, сервер, телефон)
//! регистрироваться в общем P2P-рое, обмениваться телеметрией (скорость tok/s, загрузка CPU),
//! находить друг друга и распределять генерацию задач без центрального координатора.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Информация об узле в децентрализованном P2P рое.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodePeer {
    pub id: String,
    pub name: String,
    pub endpoint: String,
    pub model: String,
    pub tok_per_sec: f32,
    pub active_requests: usize,
    pub last_seen_epoch_sec: u64,
}

/// Менеджер P2P-роя узлов.
pub struct SwarmManager {
    pub local_node: Mutex<NodePeer>,
    peers: Mutex<HashMap<String, NodePeer>>,
}

impl SwarmManager {
    pub fn new(id: &str, name: &str, endpoint: &str, model: &str, tok_per_sec: f32) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let local_node = NodePeer {
            id: id.to_string(),
            name: name.to_string(),
            endpoint: endpoint.to_string(),
            model: model.to_string(),
            tok_per_sec,
            active_requests: 0,
            last_seen_epoch_sec: now,
        };
        Self {
            local_node: Mutex::new(local_node),
            peers: Mutex::new(HashMap::new()),
        }
    }

    /// Обновляет статус локального узла.
    pub fn update_local(&self, active_requests: usize, tok_per_sec: f32) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mut local = self.local_node.lock().unwrap();
        local.active_requests = active_requests;
        local.tok_per_sec = tok_per_sec;
        local.last_seen_epoch_sec = now;
    }

    /// Регистрирует входящий пинг или анонс от другого P2P-узла.
    pub fn register_peer(&self, mut peer: NodePeer) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        peer.last_seen_epoch_sec = now;
        let mut peers = self.peers.lock().unwrap();
        peers.insert(peer.id.clone(), peer);
    }

    /// Возвращает список всех активных пиров в рое.
    pub fn list_active_peers(&self, timeout_secs: u64) -> Vec<NodePeer> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let peers = self.peers.lock().unwrap();
        peers
            .values()
            .filter(|p| now.saturating_sub(p.last_seen_epoch_sec) <= timeout_secs)
            .cloned()
            .collect()
    }

    /// Удаляет замолчавшие узлы (ушедшие в офлайн).
    pub fn prune_stale(&self, timeout_secs: u64) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mut peers = self.peers.lock().unwrap();
        peers.retain(|_, p| now.saturating_sub(p.last_seen_epoch_sec) <= timeout_secs);
    }

    /// Выбирает лучший узел в рое для делегирования тяжелого запроса
    /// (с максимальной скоростью tok/s и минимальной очередью).
    pub fn select_best_peer(&self) -> Option<NodePeer> {
        let active = self.list_active_peers(60);
        active
            .into_iter()
            .min_by(|a, b| {
                let load_a = (a.active_requests as f32) / a.tok_per_sec.max(0.1);
                let load_b = (b.active_requests as f32) / b.tok_per_sec.max(0.1);
                load_a.partial_cmp(&load_b).unwrap_or(std::cmp::Ordering::Equal)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_swarm_registry_and_load_balancing() {
        let swarm = SwarmManager::new("node-1", "Laptop", "127.0.0.1:3030", "amiya-1.5b-q4", 13.8);

        // Добавляем внешние узлы в рой
        swarm.register_peer(NodePeer {
            id: "node-vps".into(),
            name: "Cloud-Blackwell".into(),
            endpoint: "10.0.0.5:3030".into(),
            model: "amiya-1.5b-q4".into(),
            tok_per_sec: 45.0,
            active_requests: 0,
            last_seen_epoch_sec: 0,
        });

        swarm.register_peer(NodePeer {
            id: "node-phone".into(),
            name: "Mobile-ARM".into(),
            endpoint: "192.168.1.50:3030".into(),
            model: "amiya-1.5b-q4".into(),
            tok_per_sec: 4.2,
            active_requests: 2,
            last_seen_epoch_sec: 0,
        });

        let active = swarm.list_active_peers(10);
        assert_eq!(active.len(), 2);

        // Лучший пир должен быть Cloud-Blackwell (45.0 tok/s и 0 очереди)
        let best = swarm.select_best_peer().unwrap();
        assert_eq!(best.id, "node-vps");
    }
}
