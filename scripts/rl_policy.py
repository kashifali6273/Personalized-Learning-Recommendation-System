import pandas as pd
import numpy as np
import random
import os

class RLPolicy:
    def __init__(self, merged_data_path=None, alpha=0.1, gamma=0.9, epsilon=0.2):
        """
        RL Policy initialization
        :param merged_data_path: path to merged predictions + clusters CSV (optional)
        :param alpha: learning rate
        :param gamma: discount factor
        :param epsilon: exploration rate
        """
        self.data_path = merged_data_path
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}  # {(state, action): value}
        self.students = None

        # Load dataset if path provided
        if self.data_path:
            self._load_data()

    def _load_data(self):
        """Load merged student dataset with clusters and predictions"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")
        
        self.students = pd.read_csv(self.data_path)
        required_cols = {"user_id", "cluster", "cluster_label", "predicted_label", "predicted_proba"}
        if not required_cols.issubset(self.students.columns):
            raise ValueError(f"Merged dataset missing required columns: {required_cols - set(self.students.columns)}")
        
        # Fill missing clusters if any
        self.students['cluster'] = self.students['cluster'].fillna(-1).astype(int)
        self.students['cluster_label'] = self.students['cluster_label'].fillna("Unknown")
        print(f"✅ Loaded merged dataset from {self.data_path} with shape {self.students.shape}")

    def get_state(self, student_id):
        """State is defined as (cluster, last_skill)"""
        student = self.students[self.students["user_id"] == student_id]
        if student.empty:
            return None
        
        cluster = student["cluster"].iloc[0]
        # For simplicity, last skill = last number in list_skills (if exists)
        skills = str(student["list_skills"].iloc[0]).split(";") if "list_skills" in student.columns else []
        last_skill = skills[-1] if skills else "none"
        return (cluster, last_skill)

    def get_actions(self, state):
        """All unique skills available in the dataset as possible actions"""
        if "list_skills" not in self.students.columns:
            return []
        all_skills = self.students["list_skills"].dropna().astype(str).tolist()
        actions = set()
        for s in all_skills:
            actions.update(s.split(";"))
        return list(actions)

    def choose_action(self, state):
        """Epsilon-greedy action selection"""
        actions = self.get_actions(state)
        if not actions:
            return None
        if random.uniform(0, 1) < self.epsilon:
            return random.choice(actions)  # explore
        q_values = [self.q_table.get((state, a), 0.0) for a in actions]
        return actions[int(np.argmax(q_values))]  # exploit

    def get_reward(self, student_id):
        """Reward based on predicted probability if available"""
        student = self.students[self.students["user_id"] == student_id]
        if student.empty:
            return 0.0
        if "predicted_proba" in student.columns:
            return float(student["predicted_proba"].iloc[0])
        return int(student["predicted_label"].iloc[0])

    def update_q_table(self, state, action, reward, next_state):
        """Update Q-table using Bellman equation"""
        old_value = self.q_table.get((state, action), 0.0)
        next_actions = self.get_actions(next_state) if next_state else []
        next_max = max([self.q_table.get((next_state, a), 0.0) for a in next_actions], default=0.0)
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table[(state, action)] = new_value

    def train(self, episodes=100):
        """Run Q-learning training for all students"""
        if self.students is None or self.students.empty:
            raise ValueError("Dataset not loaded or empty. Either provide merged_data_path or assign self.students.")
        
        user_ids = self.students["user_id"].unique().tolist()
        for _ in range(episodes):
            student_id = random.choice(user_ids)
            state = self.get_state(student_id)
            if state is None:
                continue
            action = self.choose_action(state)
            reward = self.get_reward(student_id)
            next_state = self.get_state(student_id)
            self.update_q_table(state, action, reward, next_state)

    def recommend(self, student_id, top_k=3):
        """Recommend top K actions (skills) for a student"""
        state = self.get_state(student_id)
        if state is None:
            return []
        actions = self.get_actions(state)
        q_values = [(a, self.q_table.get((state, a), 0.0)) for a in actions]
        q_values.sort(key=lambda x: x[1], reverse=True)
        return [a for a, _ in q_values[:top_k]]
