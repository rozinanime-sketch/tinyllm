//! Граф сущностей и связей лора (Lore Knowledge Graph) на чистом Rust (std only).
//!
//! Связывает персонажей, операторов, отряды, фракции, расы, происхождение и родственные узы.
//! Позволяет решать сложные многошаговые вопросы (Multi-hop RAG):
//! например, «Кто командует отрядом, где служит Кроос?» ->
//! 1-й шаг: Кроос входит в «Reserve Op Team A1»;
//! 2-й шаг: Командир «Reserve Op Team A1» — Фанг.

use std::collections::{HashMap, HashSet};

/// Типы отношений между сущностями в лоре Arknights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Relation {
    /// Принадлежность к отряду или организации (Оператор -> Отряд/Фракция)
    MemberOf,
    /// Обратное отношение (Отряд/Фракция -> Оператор)
    HasMember,
    /// Руководство (Оператор -> Отряд/Фракция)
    LeaderOf,
    /// Обратное руководство (Отряд/Фракция -> Руководитель/Капитан)
    LedBy,
    /// Совместная служба в одном отряде (Оператор <-> Оператор)
    Teammate,
    /// Семья и близкие родственники (сестры, братья, дяди)
    Family,
    /// Соперничество / Оппоненты
    Rival,
    /// Место рождения или фракционная родина
    Origin,
    /// Раса
    Race,
}

impl Relation {
    pub fn inverse(&self) -> Option<Relation> {
        match self {
            Relation::MemberOf => Some(Relation::HasMember),
            Relation::HasMember => Some(Relation::MemberOf),
            Relation::LeaderOf => Some(Relation::LedBy),
            Relation::LedBy => Some(Relation::LeaderOf),
            Relation::Teammate => Some(Relation::Teammate),
            Relation::Family => Some(Relation::Family),
            Relation::Rival => Some(Relation::Rival),
            _ => None,
        }
    }
}

/// Узел графа (сущность лора).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityNode {
    pub name: String,
    pub kind: String, // "operator", "faction", "team", "race", "place"
}

/// Канонический статический граф сущностей лора для быстрого доступа.
pub static CANONICAL_GRAPH: std::sync::LazyLock<LoreGraph> = std::sync::LazyLock::new(LoreGraph::new);

/// Шаг обхода в графе: (исходный узел, отношение, целевой узел).
pub type GraphEdge = (String, Relation, String);

/// Интернированный целочисленный идентификатор сущности для сверхбыстрого обхода графа без аллокаций.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntityId(pub u32);

/// Граф сущностей лора Arknights.
#[derive(Clone, Debug, Default)]
pub struct LoreGraph {
    nodes: HashMap<String, EntityNode>,
    /// Исходящие связи: name -> Vec<(Relation, target_name)>
    edges: HashMap<String, Vec<(Relation, String)>>,
    /// Входящие связи: target_name -> Vec<(Relation, source_name)>
    reverse_edges: HashMap<String, Vec<(Relation, String)>>,
    /// Псевдонимы и русские имена: alias_lower -> canonical_name
    aliases: HashMap<String, String>,

    /// Интернированные сущности
    id_to_name: Vec<String>,
    name_to_id: HashMap<String, EntityId>,
    edges_by_id: HashMap<EntityId, Vec<(Relation, EntityId)>>,
    reverse_edges_by_id: HashMap<EntityId, Vec<(Relation, EntityId)>>,
}

/// Проверяет совпадение термина в тексте с соблюдением границ слов (для латиницы и кириллицы)
/// или от 2 иероглифов (для CJK). Предотвращает ложные срабатывания вроде «ли» внутри «лидер».
pub fn matches_term(text: &str, term: &str) -> bool {
    let t_lower = text.to_lowercase();
    let term_lower = term.to_lowercase();
    if term_lower.is_empty() {
        return false;
    }
    if term_lower.chars().any(crate::names::is_cjk) {
        return term_lower.chars().count() >= 2 && t_lower.contains(&term_lower);
    }
    let mut search_from = 0;
    while let Some(rel_pos) = t_lower[search_from..].find(&term_lower) {
        let pos = search_from + rel_pos;
        let end = pos + term_lower.len();
        let left_boundary = pos == 0 || !t_lower[..pos].chars().next_back().is_some_and(|c| c.is_alphanumeric());
        let right_boundary = end == t_lower.len() || !t_lower[end..].chars().next().is_some_and(|c| c.is_alphanumeric());
        if left_boundary && right_boundary {
            return true;
        }
        search_from = pos + 1;
        while !t_lower.is_char_boundary(search_from) && search_from < t_lower.len() {
            search_from += 1;
        }
    }
    false
}

impl LoreGraph {
    pub fn new() -> Self {
        let mut g = LoreGraph {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            reverse_edges: HashMap::new(),
            aliases: HashMap::new(),
            id_to_name: Vec::new(),
            name_to_id: HashMap::new(),
            edges_by_id: HashMap::new(),
            reverse_edges_by_id: HashMap::new(),
        };
        g.populate_canonical_arknights_relations();

        let store_env = std::env::var("TL_STORE").unwrap_or_else(|_| "data/store".to_string());
        let store_path = std::path::Path::new(&store_env);
        if store_path.exists() {
            let _ = g.populate_from_store_dir(store_path);
        } else if std::path::Path::new("../../data/store").exists() {
            let _ = g.populate_from_store_dir("../../data/store");
        }

        g
    }

    /// Загружает проверенные псевдонимы и метаданные операторов из каталога хранилища (data/store).
    pub fn populate_from_store_dir(&mut self, store_dir: impl AsRef<std::path::Path>) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
        use std::io::BufRead;
        let store = store_dir.as_ref();
        let mut count = 0;

        // 1. Загрузка псевдонимов из aliases.jsonl
        let aliases_path = store.join("aliases.jsonl");
        if aliases_path.exists() {
            let file = std::fs::File::open(&aliases_path)?;
            let reader = std::io::BufReader::new(file);
            for line in reader.lines() {
                let l = line?;
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&l) {
                    if val["verified"].as_bool().unwrap_or(false) {
                        if let (Some(alias), Some(canonical)) = (val["alias"].as_str(), val["canonical"].as_str()) {
                            self.add_alias(alias, canonical);
                            count += 1;
                        }
                    }
                }
            }
        }

        // 2. Загрузка документов операторов из documents.jsonl
        let docs_path = store.join("documents.jsonl");
        if docs_path.exists() {
            let file = std::fs::File::open(&docs_path)?;
            let reader = std::io::BufReader::new(file);
            for line in reader.lines() {
                let l = line?;
                if !l.contains("\"kind\":\"operator_file\"") {
                    continue;
                }
                if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&l) {
                    let meta = &doc["metadata"];
                    let name = match meta["name"].as_str() {
                        Some(n) => n,
                        None => continue,
                    };
                    self.add_node(name, "operator");

                    // Фракция / Нация
                    if let Some(nation) = meta["nation"].as_str() {
                        if !nation.is_empty() && nation != "none" {
                            self.add_node(nation, "faction");
                            self.add_edge(name, Relation::MemberOf, nation);
                        }
                    }

                    // Команда / Отряд
                    if let Some(team) = meta["team"].as_str() {
                        if !team.is_empty() && team != "none" {
                            self.add_node(team, "team");
                            self.add_edge(name, Relation::MemberOf, team);
                        }
                    }

                    // Парсинг тела досье: [Place of Birth] и [Race]
                    if let Some(body) = doc["body"].as_str() {
                        for line in body.lines() {
                            if let Some(p) = line.strip_prefix("[Place of Birth]") {
                                let place = p.trim();
                                if !place.is_empty() && place != "Undisclosed" && place != "Unknown" && place != "■■" {
                                    self.add_node(place, "place");
                                    self.add_edge(name, Relation::Origin, place);
                                }
                            } else if let Some(r) = line.strip_prefix("[Race]") {
                                let race = r.trim();
                                if !race.is_empty() && race != "Undisclosed" && race != "Unknown" && race != "■■" {
                                    self.add_node(race, "race");
                                    self.add_edge(name, Relation::Race, race);
                                }
                            }
                        }
                    }
                    count += 1;
                }
            }
        }

        Ok(count)
    }

    pub fn add_alias(&mut self, alias: &str, canonical: &str) {
        self.aliases.insert(alias.to_lowercase(), canonical.to_string());
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.values().map(Vec::len).sum()
    }

    pub fn get_or_intern_id(&mut self, name: &str) -> EntityId {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = EntityId(self.id_to_name.len() as u32);
        self.id_to_name.push(name.to_string());
        self.name_to_id.insert(name.to_string(), id);
        id
    }

    pub fn get_id(&self, name: &str) -> Option<EntityId> {
        self.name_to_id.get(name).copied()
    }

    pub fn get_name_by_id(&self, id: EntityId) -> Option<&str> {
        self.id_to_name.get(id.0 as usize).map(String::as_str)
    }

    pub fn add_node(&mut self, name: &str, kind: &str) {
        self.get_or_intern_id(name);
        if !self.nodes.contains_key(name) {
            self.nodes.insert(
                name.to_string(),
                EntityNode {
                    name: name.to_string(),
                    kind: kind.to_string(),
                },
            );
        }
    }

    pub fn add_edge(&mut self, source: &str, rel: Relation, target: &str) {
        self.add_node(source, "entity");
        self.add_node(target, "entity");

        let src_id = self.get_or_intern_id(source);
        let tgt_id = self.get_or_intern_id(target);

        let out = self.edges.entry(source.to_string()).or_default();
        if !out.iter().any(|(r, t)| *r == rel && t == target) {
            out.push((rel, target.to_string()));
        }

        let rev = self.reverse_edges.entry(target.to_string()).or_default();
        if !rev.iter().any(|(r, s)| *r == rel && s == source) {
            rev.push((rel, source.to_string()));
        }

        let out_id = self.edges_by_id.entry(src_id).or_default();
        if !out_id.iter().any(|(r, t)| *r == rel && *t == tgt_id) {
            out_id.push((rel, tgt_id));
        }

        let rev_id = self.reverse_edges_by_id.entry(tgt_id).or_default();
        if !rev_id.iter().any(|(r, s)| *r == rel && *s == src_id) {
            rev_id.push((rel, src_id));
        }

        // Если у отношения есть инверсия, регистрируем ее
        if let Some(inv) = rel.inverse() {
            let inv_out = self.edges.entry(target.to_string()).or_default();
            if !inv_out.iter().any(|(r, t)| *r == inv && t == source) {
                inv_out.push((inv, source.to_string()));
            }

            let inv_rev = self.reverse_edges.entry(source.to_string()).or_default();
            if !inv_rev.iter().any(|(r, s)| *r == inv && s == target) {
                inv_rev.push((inv, target.to_string()));
            }

            let inv_out_id = self.edges_by_id.entry(tgt_id).or_default();
            if !inv_out_id.iter().any(|(r, t)| *r == inv && *t == src_id) {
                inv_out_id.push((inv, src_id));
            }

            let inv_rev_id = self.reverse_edges_by_id.entry(src_id).or_default();
            if !inv_rev_id.iter().any(|(r, s)| *r == inv && *s == tgt_id) {
                inv_rev_id.push((inv, tgt_id));
            }
        }
    }

    /// Быстрый целочисленный обход графа без аллокаций строк (< 1 мкс).
    pub fn multi_hop_by_id(&self, start: EntityId, hops: &[Relation]) -> Vec<EntityId> {
        if hops.is_empty() {
            return vec![start];
        }

        let mut current = vec![start];
        let mut next = Vec::new();

        for &rel in hops {
            next.clear();
            for &item in &current {
                if let Some(targets) = self.edges_by_id.get(&item) {
                    for &(r, t) in targets {
                        if r == rel && !next.contains(&t) {
                            next.push(t);
                        }
                    }
                }
            }
            std::mem::swap(&mut current, &mut next);
            if current.is_empty() {
                break;
            }
        }

        current
    }

    /// Возвращает всех целевых соседей узла `source` по отношению `rel`.
    pub fn get_targets(&self, source: &str, rel: Relation) -> Vec<String> {
        self.edges
            .get(source)
            .map(|list| {
                list.iter()
                    .filter(|(r, _)| *r == rel)
                    .map(|(_, t)| t.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Возвращает всех непосредственных соседей сущности (входящие и исходящие рёбра).
    pub fn get_all_neighbors(&self, entity: &str) -> Vec<String> {
        let mut neighbors = Vec::new();
        if let Some(list) = self.edges.get(entity) {
            for (_, t) in list {
                if !neighbors.contains(t) {
                    neighbors.push(t.clone());
                }
            }
        }
        if let Some(list) = self.reverse_edges.get(entity) {
            for (_, s) in list {
                if !neighbors.contains(s) {
                    neighbors.push(s.clone());
                }
            }
        }
        neighbors
    }

    /// Возвращает все источники узла `target` по отношению `rel`.
    pub fn get_sources(&self, target: &str, rel: Relation) -> Vec<String> {
        self.reverse_edges
            .get(target)
            .map(|list| {
                list.iter()
                    .filter(|(r, _)| *r == rel)
                    .map(|(_, s)| s.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Многошаговый обход по цепочке отношений:
    /// `start` -(hops[0])-> intermediate -(hops[1])-> target...
    pub fn multi_hop(&self, start: &str, hops: &[Relation]) -> Vec<String> {
        if hops.is_empty() {
            return vec![start.to_string()];
        }

        // Если сущность интернирована, выполняем быстрый целочисленный обход (< 1 мкс)
        if let Some(start_id) = self.get_id(start) {
            let res_ids = self.multi_hop_by_id(start_id, hops);
            return res_ids
                .into_iter()
                .filter_map(|id| self.get_name_by_id(id).map(String::from))
                .collect();
        }

        let mut current: HashSet<String> = HashSet::new();
        current.insert(start.to_string());

        for &rel in hops {
            let mut next = HashSet::new();
            for item in &current {
                for target in self.get_targets(item, rel) {
                    next.insert(target);
                }
            }
            if next.is_empty() {
                return Vec::new();
            }
            current = next;
        }

        current.into_iter().collect()
    }

    /// Поиск пути между двумя сущностями (BFS до `max_depth` шагов).
    pub fn find_path(&self, start: &str, goal: &str, max_depth: usize) -> Option<Vec<GraphEdge>> {
        if start == goal {
            return Some(Vec::new());
        }

        let mut queue: std::collections::VecDeque<(String, Vec<GraphEdge>)> =
            std::collections::VecDeque::new();
        let mut visited: HashSet<String> = HashSet::new();

        queue.push_back((start.to_string(), Vec::new()));
        visited.insert(start.to_string());

        while let Some((curr, path)) = queue.pop_front() {
            if path.len() >= max_depth {
                continue;
            }

            if let Some(edges) = self.edges.get(&curr) {
                for (rel, next) in edges {
                    let mut new_path = path.clone();
                    new_path.push((curr.clone(), *rel, next.clone()));

                    if next == goal {
                        return Some(new_path);
                    }

                    if !visited.contains(next) {
                        visited.insert(next.clone());
                        queue.push_back((next.clone(), new_path));
                    }
                }
            }
        }

        None
    }

    /// Автоматическое расширение поискового запроса для многошаговых вопросов.
    /// Анализирует вопрос на наличие сущностей и намерений (лидер, отряд, семья, соперники)
    /// и дополняет поисковый запрос найденными смежными сущностями из графа лора.
    pub fn expand_query_multihop(&self, query: &str) -> Option<String> {
        let q_lower = query.to_lowercase();

        // 1. Поиск сущностей, присутствующих в вопросе (с проверкой границ слов)
        let mut found_entities = Vec::new();
        for name in self.nodes.keys() {
            if matches_term(query, name) {
                found_entities.push(name.clone());
            }
        }
        for (alias, canonical) in &self.aliases {
            if matches_term(query, alias) && !found_entities.contains(canonical) {
                found_entities.push(canonical.clone());
            }
        }
        // Сортируем: длинные имена вперед
        found_entities.sort_by_key(|n| std::cmp::Reverse(n.len()));

        if found_entities.is_empty() {
            return None;
        }

        let mut additions = Vec::new();

        // 2. Распознавание многошаговых намерений
        let asks_leader = q_lower.contains("leader")
            || q_lower.contains("captain")
            || q_lower.contains("commander")
            || q_lower.contains("командир")
            || q_lower.contains("лидер")
            || q_lower.contains("глава")
            || q_lower.contains("капитан");

        let asks_team = q_lower.contains("squad")
            || q_lower.contains("team")
            || q_lower.contains("teammate")
            || q_lower.contains("отряд")
            || q_lower.contains("напарник")
            || q_lower.contains("сослужив");

        let asks_faction = q_lower.contains("faction")
            || q_lower.contains("organization")
            || q_lower.contains("organisation")
            || q_lower.contains("фракци")
            || q_lower.contains("организаци");

        let asks_family = q_lower.contains("sister")
            || q_lower.contains("brother")
            || q_lower.contains("family")
            || q_lower.contains("relative")
            || q_lower.contains("sibling")
            || q_lower.contains("father")
            || q_lower.contains("mother")
            || q_lower.contains("сестр")
            || q_lower.contains("брат")
            || q_lower.contains("семь")
            || q_lower.contains("родствен");

        let asks_rival = q_lower.contains("rival")
            || q_lower.contains("enemy")
            || q_lower.contains("соперник")
            || q_lower.contains("враг");

        for entity in &found_entities {
            if asks_leader {
                // Путь 1: Персонаж -> Отряд -> Лидер
                let teams = self.get_targets(entity, Relation::MemberOf);
                for t in &teams {
                    additions.push(t.clone());
                    let leaders = self.get_targets(t, Relation::LedBy);
                    for l in leaders {
                        additions.push(l);
                    }
                }
                // Путь 2: Сама сущность — организация/отряд, ищем ее лидера
                let direct_leaders = self.get_targets(entity, Relation::LedBy);
                for l in direct_leaders {
                    additions.push(l);
                }
            }

            if asks_team || asks_faction {
                let teams = self.get_targets(entity, Relation::MemberOf);
                for t in teams {
                    additions.push(t.clone());
                    // Напарников подмешиваем только для небольших тактических отрядов (squad <= 6 человек).
                    // Для больших фракций (Rhodes Island, Laterano) сотни имен операторов не забивают поисковый запрос!
                    if asks_team && !asks_faction {
                        let mates = self.get_targets(&t, Relation::HasMember);
                        if mates.len() <= 6 {
                            for m in mates {
                                if m != *entity {
                                    additions.push(m);
                                }
                            }
                        }
                    }
                }
            }

            if asks_family {
                let relatives = self.get_targets(entity, Relation::Family);
                for r in relatives {
                    additions.push(r);
                }
            }

            if asks_rival {
                let rivals = self.get_targets(entity, Relation::Rival);
                for r in rivals {
                    additions.push(r);
                }
            }
        }

        if additions.is_empty() {
            return None;
        }

        // Убираем дубликаты
        additions.sort();
        additions.dedup();
        // Оставляем только те, которых еще нет в самом запросе
        let new_terms: Vec<String> = additions
            .into_iter()
            .filter(|term| !q_lower.contains(&term.to_lowercase()))
            .collect();

        if new_terms.is_empty() {
            return None;
        }

        Some(format!("{query} {}", new_terms.join(" ")))
    }

    /// Синтезирует цепочки связей графа в фактологический контекст для модели (GraphRAG Context Synthesis).
    /// Преобразует многошаговые отношения сущностей (отряды, командиры, семьи, фракции) в компактные факты:
    /// `"[Связи графа: Kroos -> Отряд: Reserve Op Team A1 -> Командир: Fang]"`
    pub fn synthesize_relation_paths(&self, query: &str) -> Option<String> {
        let q_lower = query.to_lowercase();

        // 1. Поиск сущностей, присутствующих в вопросе (с проверкой границ слов)
        let mut found_entities = Vec::new();
        for name in self.nodes.keys() {
            if matches_term(query, name) {
                found_entities.push(name.clone());
            }
        }
        for (alias, canonical) in &self.aliases {
            if matches_term(query, alias) && !found_entities.contains(canonical) {
                found_entities.push(canonical.clone());
            }
        }
        found_entities.sort_by_key(|n| std::cmp::Reverse(n.len()));
        if found_entities.is_empty() {
            return None;
        }

        let asks_leader = q_lower.contains("leader")
            || q_lower.contains("captain")
            || q_lower.contains("commander")
            || q_lower.contains("командир")
            || q_lower.contains("лидер")
            || q_lower.contains("глава")
            || q_lower.contains("капитан")
            || q_lower.contains("руковод");

        let asks_team = q_lower.contains("squad")
            || q_lower.contains("team")
            || q_lower.contains("teammate")
            || q_lower.contains("отряд")
            || q_lower.contains("напарник")
            || q_lower.contains("сослужив");

        let asks_faction = q_lower.contains("faction")
            || q_lower.contains("organization")
            || q_lower.contains("organisation")
            || q_lower.contains("фракци")
            || q_lower.contains("организаци");

        let asks_family = q_lower.contains("sister")
            || q_lower.contains("brother")
            || q_lower.contains("family")
            || q_lower.contains("relative")
            || q_lower.contains("sibling")
            || q_lower.contains("father")
            || q_lower.contains("mother")
            || q_lower.contains("сестр")
            || q_lower.contains("брат")
            || q_lower.contains("семь")
            || q_lower.contains("родствен");

        if !asks_leader && !asks_team && !asks_faction && !asks_family {
            return None;
        }

        let mut paths = Vec::new();

        for entity in &found_entities {
            let mut entity_paths = Vec::new();

            if asks_leader {
                // Многошаговый путь: Персонаж -> Отряд -> Командир
                let teams = self.get_targets(entity, Relation::MemberOf);
                for t in &teams {
                    let leaders = self.get_targets(t, Relation::LedBy);
                    for l in &leaders {
                        entity_paths.push(format!("{entity} -> Отряд: {t} -> Командир: {l}"));
                    }
                }
                // Прямое руководство организацией/отрядом
                let direct_leaders = self.get_targets(entity, Relation::LedBy);
                for l in &direct_leaders {
                    entity_paths.push(format!("{entity} -> Лидер/Командир: {l}"));
                }
                let commands = self.get_targets(entity, Relation::LeaderOf);
                for c in &commands {
                    entity_paths.push(format!("{entity} -> Командует: {c}"));
                }
            }

            if asks_team {
                let teams = self.get_targets(entity, Relation::MemberOf);
                for t in &teams {
                    let mut mates = self.get_targets(t, Relation::HasMember);
                    mates.retain(|m| m != entity);
                    // Перечисляем состав только для тактических отрядов (squad <= 6 человек),
                    // чтобы не раздувать контекст перечислением сотен операторов фракции
                    if !mates.is_empty() && mates.len() <= 6 {
                        entity_paths.push(format!("{entity} -> Отряд: {t} (Состав: {})", mates.join(", ")));
                    } else if mates.len() <= 6 {
                        entity_paths.push(format!("{entity} -> Отряд: {t}"));
                    }
                }
            }

            if asks_faction {
                let factions = self.get_targets(entity, Relation::MemberOf);
                for f in &factions {
                    entity_paths.push(format!("{entity} -> Организация/Фракция: {f}"));
                }
            }

            if asks_family {
                let relatives = self.get_targets(entity, Relation::Family);
                if !relatives.is_empty() {
                    entity_paths.push(format!("{entity} -> Семья/Родственники: {}", relatives.join(", ")));
                }
            }

            paths.extend(entity_paths);
        }

        if paths.is_empty() {
            return None;
        }

        paths.sort();
        paths.dedup();
        Some(format!("[Связи графа: {}]", paths.join("; ")))
    }

    /// Инициализация ключевых канонических связей лора Arknights.
    fn populate_canonical_arknights_relations(&mut self) {
        // --- 1. Reserve Op Teams (Отряды резерва Родоса) ---
        // Team A1
        let a1 = "Reserve Op Team A1";
        self.add_node(a1, "team");
        self.add_edge("Fang", Relation::LeaderOf, a1);
        for op in ["Fang", "Kroos", "Beagle", "Lava", "Hibiscus"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, a1);
        }
        self.add_teammates(&["Fang", "Kroos", "Beagle", "Lava", "Hibiscus"]);

        // Team A4
        let a4 = "Reserve Op Team A4";
        self.add_node(a4, "team");
        self.add_edge("Yato", Relation::LeaderOf, a4);
        for op in ["Yato", "Noir Corne", "Rangers", "Durin", "12F"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, a4);
        }
        self.add_teammates(&["Yato", "Noir Corne", "Rangers", "Durin", "12F"]);

        // Team A6
        let a6 = "Reserve Op Team A6";
        self.add_node(a6, "team");
        self.add_edge("Orchid", Relation::LeaderOf, a6);
        for op in ["Orchid", "Spot", "Catapult", "Midnight", "Popukar"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, a6);
        }
        self.add_teammates(&["Orchid", "Spot", "Catapult", "Midnight", "Popukar"]);

        // Action 4
        let act4 = "Op Team A4";
        self.add_node(act4, "team");
        self.add_edge("Melantha", Relation::LeaderOf, act4);
        for op in ["Melantha", "Cardigan", "Steward", "Ansel", "Adnachiel"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, act4);
        }
        self.add_teammates(&["Melantha", "Cardigan", "Steward", "Ansel", "Adnachiel"]);

        // --- 2. Ключевые фракции и лидеры ---
        // Rhodes Island
        let ri = "Rhodes Island";
        self.add_node(ri, "faction");
        self.add_edge("Amiya", Relation::LeaderOf, ri);
        self.add_edge("Kal'tsit", Relation::LeaderOf, ri);
        self.add_edge("Doctor", Relation::LeaderOf, ri);

        // Penguin Logistics
        let pl = "Penguin Logistics";
        self.add_node(pl, "faction");
        self.add_edge("Emperor", Relation::LeaderOf, pl);
        for op in ["Texas", "Exusiai", "Croissant", "Sora", "Mostima"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, pl);
        }
        self.add_teammates(&["Texas", "Exusiai", "Croissant", "Sora", "Mostima"]);

        // Karlan Commercial / Kjerag
        let kc = "Karlan Trade";
        self.add_node(kc, "faction");
        self.add_edge("SilverAsh", Relation::LeaderOf, kc);
        for op in ["SilverAsh", "Pramanix", "Cliffheart", "Matterhorn", "Courier", "Gnosis", "Degenbrecher"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, kc);
        }

        // Glasgow Gang
        let glasgow = "Glasgow";
        self.add_node(glasgow, "faction");
        self.add_edge("Siege", Relation::LeaderOf, glasgow);
        for op in ["Siege", "Indra", "Morgan", "Dagda"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, glasgow);
        }
        self.add_teammates(&["Siege", "Indra", "Morgan", "Dagda"]);

        // Lee's Detective Agency
        let lda = "Lee's Detective Agency";
        self.add_node(lda, "faction");
        self.add_edge("Lee", Relation::LeaderOf, lda);
        for op in ["Lee", "Aak", "Waai Fu", "Jaye"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, lda);
        }
        self.add_teammates(&["Lee", "Aak", "Waai Fu", "Jaye"]);

        // Pinus Sylvestris (Рыцари Казимежа)
        let ps = "Pinus Sylvestris";
        self.add_node(ps, "faction");
        self.add_edge("Flametail", Relation::LeaderOf, ps);
        for op in ["Flametail", "Fartooth", "Wild Mane", "Ashlock", "Justice Knight"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, ps);
        }
        self.add_teammates(&["Flametail", "Fartooth", "Wild Mane", "Ashlock", "Justice Knight"]);

        // Ursus Student Self-Governing Group
        let ussg = "Ursus Student Self-Governing Group";
        self.add_node(ussg, "faction");
        self.add_edge("Zima", Relation::LeaderOf, ussg);
        for op in ["Zima", "Rosa", "Istina", "Gummy", "Leto"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, ussg);
        }
        self.add_teammates(&["Zima", "Rosa", "Istina", "Gummy", "Leto"]);

        // Rhine Lab
        let rl = "Rhine Lab";
        self.add_node(rl, "faction");
        self.add_edge("Kirsten Wright", Relation::LeaderOf, rl);
        self.add_edge("Saria", Relation::LeaderOf, rl);
        for op in ["Saria", "Silence", "Ifrit", "Ptilopsis", "Mayer", "Magallan", "Dorothy", "Muelsyse"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, rl);
        }

        // Abyssal Hunters
        let ah = "Abyssal Hunters";
        self.add_node(ah, "faction");
        self.add_edge("Gladiia", Relation::LeaderOf, ah);
        for op in ["Gladiia", "Skadi", "Specter", "Ulpianus", "Andreana"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, ah);
        }

        // Team Rainbow
        let r6 = "Team Rainbow";
        self.add_node(r6, "faction");
        self.add_edge("Ash", Relation::LeaderOf, r6);
        for op in ["Ash", "Tachanka", "Blitz", "Frost", "Ela", "Doc", "Iana", "Fuze"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, r6);
        }

        // Lungmen Guard Department (LGD)
        let lgd = "Lungmen Guard Department";
        self.add_node(lgd, "faction");
        self.add_edge("Wei Yenwu", Relation::LeaderOf, lgd);
        self.add_edge("Ch'en", Relation::LeaderOf, lgd);
        for op in ["Ch'en", "Hoshiguma", "Swire"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, lgd);
        }

        // Blacksteel Worldwide
        let bsw = "Blacksteel Worldwide";
        self.add_node(bsw, "faction");
        self.add_edge("Cliff", Relation::LeaderOf, bsw);
        for op in ["Jessica", "Franka", "Liskarm", "Vanilla"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, bsw);
        }

        // Followers
        let fol = "Followers";
        self.add_node(fol, "faction");
        for op in ["Nearl", "Shining", "Nightingale"] {
            self.add_node(op, "operator");
            self.add_edge(op, Relation::MemberOf, fol);
        }
        self.add_teammates(&["Nearl", "Shining", "Nightingale"]);

        // --- 3. Семья и родственные связи ---
        self.add_family("SilverAsh", "Pramanix");
        self.add_family("SilverAsh", "Cliffheart");
        self.add_family("Pramanix", "Cliffheart");

        self.add_family("Lava", "Hibiscus");

        self.add_family("Nearl", "Blemishine");
        self.add_family("Nearl", "Młynar");
        self.add_family("Blemishine", "Młynar");
        self.add_family("Nearl", "Whislash");
        self.add_family("Blemishine", "Whislash");

        self.add_family("Ch'en", "Talulah");
        self.add_family("Ch'en", "Swire");

        self.add_family("Eblana", "Reed");

        // --- 4. Соперники / Отношения ---
        self.add_edge("Texas", Relation::Rival, "Lappland");
        self.add_edge("Ch'en", Relation::Rival, "Talulah");

        // --- 5. Популярные псевдонимы и русские транслитерации ---
        for (a, c) in [
            ("кроос", "Kroos"),
            ("крус", "Kroos"),
            ("фанг", "Fang"),
            ("бигл", "Beagle"),
            ("лава", "Lava"),
            ("гибискус", "Hibiscus"),
            ("амия", "Amiya"),
            ("сильверах", "SilverAsh"),
            ("сильвераш", "SilverAsh"),
            ("серебро", "SilverAsh"),
            ("праманикс", "Pramanix"),
            ("клифхарт", "Cliffheart"),
            ("техас", "Texas"),
            ("лапланд", "Lappland"),
            ("эксузиай", "Exusiai"),
            ("эксузия", "Exusiai"),
            ("зима", "Zima"),
            ("роса", "Rosa"),
            ("истина", "Istina"),
            ("гуми", "Gummy"),
            ("лето", "Leto"),
            ("чэнь", "Ch'en"),
            ("талула", "Talulah"),
            ("сария", "Saria"),
            ("сайленс", "Silence"),
            ("ифрит", "Ifrit"),
            ("скади", "Skadi"),
            ("спектер", "Specter"),
            ("гладия", "Gladiia"),
            ("пингвин", "Penguin Logistics"),
            ("родос", "Rhodes Island"),
        ] {
            self.add_alias(a, c);
        }
    }

    fn add_teammates(&mut self, members: &[&str]) {
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                self.add_edge(members[i], Relation::Teammate, members[j]);
            }
        }
    }

    fn add_family(&mut self, a: &str, b: &str) {
        self.add_edge(a, Relation::Family, b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_hop_traversal_finds_kroos_squad_leader() {
        let g = LoreGraph::new();

        // 1. Кроос -> Отряд -> Лидер
        let leaders = g.multi_hop("Kroos", &[Relation::MemberOf, Relation::LedBy]);
        assert_eq!(leaders, vec!["Fang".to_string()]);

        // 2. Фанг -> Отряд -> Напарники
        let mut teammates = g.get_targets("Kroos", Relation::Teammate);
        teammates.sort();
        assert_eq!(teammates, vec!["Beagle", "Fang", "Hibiscus", "Lava"]);
    }

    #[test]
    fn matches_term_respects_word_boundaries() {
        assert!(matches_term("Кто такой Ли?", "Ли"));
        assert!(matches_term("Кто лидер острова Родос?", "Родос"));
        // «Ли» не должно ложно срабатывать внутри слова «лидер»
        assert!(!matches_term("Кто лидер острова Родос?", "Ли"));
        // «Amiya» в английском
        assert!(matches_term("Who is Amiya?", "Amiya"));
        assert!(!matches_term("Who is Amiyamart?", "Amiya"));
    }

    #[test]
    fn family_relations_work_bidirectionally() {
        let g = LoreGraph::new();

        let relatives_silverash = g.get_targets("SilverAsh", Relation::Family);
        assert!(relatives_silverash.contains(&"Pramanix".to_string()));
        assert!(relatives_silverash.contains(&"Cliffheart".to_string()));

        let relatives_cliffheart = g.get_targets("Cliffheart", Relation::Family);
        assert!(relatives_cliffheart.contains(&"SilverAsh".to_string()));
    }

    #[test]
    fn multi_hop_query_expansion() {
        let g = LoreGraph::new();

        // Вопрос на английском о командире отряда Кроос
        let q1 = "Who is the leader of the squad Kroos belongs to?";
        let exp1 = g.expand_query_multihop(q1).expect("should expand");
        assert!(exp1.contains("Fang"), "expanded query should contain Fang: {exp1}");
        assert!(exp1.contains("Reserve Op Team A1"), "expanded query should contain squad: {exp1}");

        // Вопрос на русском о командире отряда Кроос
        let q2 = "Кто командир отряда, где служит Kroos?";
        let exp2 = g.expand_query_multihop(q2).expect("should expand");
        assert!(exp2.contains("Fang"), "expanded query should contain Fang: {exp2}");

        // Вопрос о родственниках SilverAsh
        let q3 = "Who is SilverAsh's sister?";
        let exp3 = g.expand_query_multihop(q3).expect("should expand");
        assert!(exp3.contains("Pramanix"), "expanded query should contain sister: {exp3}");

        // Вопрос о лидере Penguin Logistics
        let q4 = "Who is the leader of Penguin Logistics?";
        let exp4 = g.expand_query_multihop(q4).expect("should expand");
        assert!(exp4.contains("Emperor"), "expanded query should contain Emperor: {exp4}");

        // Вопрос на русском с кириллическим именем «Кроос»
        let q5 = "Кто командир отряда, где служит Кроос?";
        let exp5 = g.expand_query_multihop(q5).expect("should expand with Russian alias");
        assert!(exp5.contains("Fang"), "expanded query should contain Fang: {exp5}");
    }

    #[test]
    fn lore_graph_loads_nodes_and_edges() {
        let g = LoreGraph::new();
        // Граф содержит сущности как из канонических отрядов, так и из хранилища (если доступно)
        assert!(g.node_count() >= 50, "nodes: {}", g.node_count());
        assert!(g.edge_count() >= 100, "edges: {}", g.edge_count());
    }

    #[test]
    fn relation_path_synthesis_multi_hop_for_graph_rag() {
        let g = LoreGraph::new();

        // 1. Многошаговый вопрос о командире Кроос через отряд
        let q1 = "Кто командир отряда, где служит Кроос?";
        let synth1 = g.synthesize_relation_paths(q1).expect("should synthesize graph context");
        assert!(synth1.contains("Kroos -> Отряд: Reserve Op Team A1 -> Командир: Fang"), "got: {synth1}");

        // 2. Вопрос о родственниках Cliffheart
        let q2 = "Who is the sister of Cliffheart?";
        let synth2 = g.synthesize_relation_paths(q2).expect("should synthesize graph context");
        assert!(synth2.contains("Cliffheart -> Семья/Родственники:"), "got: {synth2}");
        assert!(synth2.contains("Pramanix"), "got: {synth2}");

        // 3. Вопрос о руководителе фракции
        let q3 = "Who is the leader of Penguin Logistics?";
        let synth3 = g.synthesize_relation_paths(q3).expect("should synthesize graph context");
        assert!(synth3.contains("Penguin Logistics -> Лидер/Командир: Emperor"), "got: {synth3}");
    }

    #[test]
    fn test_interned_entity_id_traversal_speed() {
        let mut g = LoreGraph::default();
        g.populate_canonical_arknights_relations();

        let kroos_id = g.get_id("Kroos").expect("Kroos interned");
        let t0 = std::time::Instant::now();

        // 10 000 обходов по графу
        for _ in 0..10_000 {
            let res = g.multi_hop_by_id(kroos_id, &[Relation::MemberOf, Relation::LedBy]);
            assert!(!res.is_empty());
        }

        let elapsed = t0.elapsed();
        let per_op = elapsed / 10_000;
        println!("10 000 multi-hop traversals took {:?} ({:?}/op)", elapsed, per_op);
        // В debug-сборке при конкурентных тестах допускаем запас до 20 мкс, в release — до 2 мкс
        let max_expected = if cfg!(debug_assertions) {
            std::time::Duration::from_micros(20)
        } else {
            std::time::Duration::from_micros(2)
        };
        assert!(per_op < max_expected, "per_op {:?} exceeded {:?}", per_op, max_expected);
    }
}
