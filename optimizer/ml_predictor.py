import numpy as np
from sklearn.ensemble import RandomForestRegressor
from typing import Dict, Any

class InitialConfigPredictor:
    """
    ML model predicting optimal initial FAISS index hyperparameters
    given vector dataset properties and optimization goals.
    """
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=20, random_state=42)
        self.is_trained = False
        self._bootstrap_offline_knowledge()

    def _bootstrap_offline_knowledge(self):
        """
        Bootstrap model with empirical synthetic baseline dataset mapping
        (n_vectors, dim, target_recall, mode) -> (M, efConstruction, efSearch, nlist, nprobe)
        """
        X_train = []
        y_train = []

        # Synthetic empirical rules:
        # Mode: 0 = fastest, 1 = highest_accuracy, 2 = memory_efficient, 3 = balanced
        for n_vecs in [1000, 10000, 100000, 1000000]:
            for dim in [64, 128, 512, 1536]:
                for recall in [0.8, 0.9, 0.95, 0.99]:
                    for mode_code in [0, 1, 2, 3]:
                        X_train.append([np.log10(n_vecs), dim, recall, mode_code])

                        if mode_code == 0:  # Fastest
                            # Favor lower efSearch / IVF
                            M = 12
                            efC = 32
                            efS = 8
                            nlist = int(np.sqrt(n_vecs))
                            nprobe = 2
                        elif mode_code == 1:  # Highest Accuracy
                            M = 32
                            efC = 128
                            efS = 64
                            nlist = int(np.sqrt(n_vecs))
                            nprobe = 20
                        elif mode_code == 2:  # Memory Efficient
                            M = 8
                            efC = 20
                            efS = 10
                            nlist = int(np.sqrt(n_vecs) * 2)
                            nprobe = 4
                        else:  # Balanced
                            M = 16
                            efC = 64
                            efS = 20
                            nlist = int(np.sqrt(n_vecs))
                            nprobe = 8

                        y_train.append([M, efC, efS, nlist, nprobe])

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        self.model.fit(X_train, y_train)
        self.is_trained = True

    def predict_initial_config(
        self,
        n_vectors: int,
        dimension: int,
        target_recall: float = 0.9,
        mode: str = "balanced",
    ) -> Dict[str, Any]:
        """
        Predict initial index configuration.
        """
        mode_map = {"fastest": 0, "highest_accuracy": 1, "memory_efficient": 2, "balanced": 3}
        mode_code = mode_map.get(mode.lower().replace(" ", "_"), 3)

        features = np.array([[np.log10(max(10, n_vectors)), dimension, target_recall, mode_code]])
        pred = self.model.predict(features)[0]

        M = int(np.clip(round(pred[0]), 4, 64))
        efC = int(np.clip(round(pred[1]), 16, 200))
        efS = int(np.clip(round(pred[2]), 4, 100))
        nlist = int(np.clip(round(pred[3]), 16, 500))
        nprobe = int(np.clip(round(pred[4]), 1, 50))

        # Recommend HNSW for high accuracy/balanced, IVF for high vector count or memory efficiency
        if mode == "memory_efficient" or n_vectors > 500000:
            recommended_type = "IVF"
            build_params = {"nlist": nlist}
            search_params = {"nprobe": nprobe}
        else:
            recommended_type = "HNSW"
            build_params = {"M": M, "efConstruction": efC}
            search_params = {"efSearch": efS}

        return {
            "predicted_index_type": recommended_type,
            "predicted_build_params": build_params,
            "predicted_search_params": search_params,
        }
