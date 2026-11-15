Smart API Payload Mutator (Fuzzing via Reinforcement Learning)

  1. VUE D'ENSEMBLE DU PROJET 
  Le projet Smart API Payload Mutator consiste à développer un outil de fuzzing
  intelligent capable d'adapter dynamiquement ses charges utiles (payloads) à
  l'aide de l'Apprentissage par Renforcement (Reinforcement Learning - RL).
  L'objectif est de contourner des mécanismes de sécurité (filtres WAF, expressions
  régulières, blocs logiques) en optimisant la stratégie de mutation des requêtes
  HTTP.

  2. OBJECTIFS PRINCIPAUX
  - Apprentissage adaptatif : Utiliser un agent RL pour apprendre quelles
    mutations (encodage URL, injection de caractères nuls, obfuscation, etc.)
    permettent de franchir les filtres de sécurité.
  - Environnement standardisé : Créer un environnement compatible avec Farama
    Gymnasium pour simuler les interactions entre le fuzzer et la cible.
  - Stabilité et Performance : S'appuyer sur Stable-Baselines3 (SB3) pour la
    gestion des algorithmes de Deep RL (PPO / DQN).
  - Inspiration Réelle : S'inspirer des standards de l'industrie (ex: ProjectDiscovery
    Fuzzing Templates) pour définir les règles de mutation de base.


  3. ARCHITECTURE TECHNIQUE & STACK LOGICIELLE
  --------------------------------------------------------------------------------
  - Framework RL           : Stable-Baselines3 (SB3) (Algorithmes PPO, DQN, réseaux de neurones)
  - Environnement Hacking  : Farama Gymnasium (Gestion états, actions, rewards)
  - Cible locale           : OWASP Juice Shop ou API vulnérable dédiée (Endpoints et filtres Regex/WAF)
  - Moteur de Mutation     : Python (Custom) / Requests (Transformations des payloads)


  4. SPÉCIFICATIONS FONCTIONNELLES DE L'ENVIRONNEMENT GYMNASIUM
  --------------------------------------------------------------------------------
  L'environnement personnalisé (ex: `APIFuzzerEnv-v0`) doit implémenter l'API standard :

  5. reset() :
     - Réinitialise l'état de la cible.
     - Sélectionne un payload initial de base (ex: <script>alert(1)</script> ou ' OR 1=1 --).
     - Renvoie l'observation initiale (état du payload, historique des réponses HTTP).

  6. step(action) :
     - Applique une règle de mutation spécifique au payload selon l'action choisie
       par l'agent (ex: Action 0 = Encodage Double URL, Action 1 = Commentaires SQL, etc.).
     - Envoie la requête HTTP mutée vers l'API cible.
     - Analyse la réponse HTTP (Code statut, erreurs, corps de la réponse).
     - Calcule la Récompense (reward) :
       * Pénalité forte si bloqué (HTTP 403, WAF block, Regex match).
       * Récompense intermédiaire si la structure passe mais sans succès critique (HTTP 400, 500).
       * Récompense maximale si le filtre est contourné (HTTP 200 avec exécution ou fuite).
     - Renvoie (observation, reward, terminated, truncated, info).


  7. PHASES DE DÉVELOPPEMENT (ROADMAP)
  --------------------------------------------------------------------------------
  - Phase 1 : Mise en place de l'environnement cible (Docker / Juice Shop / Endpoint ciblé).
  - Phase 2 : Implémentation du moteur de mutation (fonctions de transformations atomiques).
  - Phase 3 : Création de l'environnement Gymnasium (héritage de gymnasium.Env).
  - Phase 4 : Entraînement de l'Agent RL avec SB3 (configuration PPO/DQN, épisodes).
  - Phase 5 : Évaluation et Reporting (comparaison avec fuzzer aléatoire, export des payloads gagnants).
