import numpy as np
from filtrage import load_subject_data
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from my_csp import MyCSP
import joblib
import argparse
import mne


# --------------------------
# Entraînement
# --------------------------
def train(subject_id, runs_main, runs_pied, n_components=4):
    X, y = load_subject_data(subject_id, runs_main, runs_pied)

    pipe = Pipeline([
        ('csp', MyCSP(n_components=n_components)),
        ('scaler', StandardScaler()),
        ('lda', LinearDiscriminantAnalysis())
    ])

    scores = cross_val_score(pipe, X, y, cv=5)
    print(f"Train Subject {subject_id}: mean accuracy = {scores.mean():.3f}, std = {scores.std():.3f}")

    pipe.fit(X, y)
    joblib.dump(pipe, f"pipeline_subject_{subject_id}.pkl")

# --------------------------
# Prédiction
# --------------------------
def predict(subject_id, runs_main, runs_pied):
    X, y = load_subject_data(subject_id, runs_main, runs_pied)
    pipe = joblib.load(f"pipeline_subject_{subject_id}.pkl")

    correct = 0
    for i, epoch in enumerate(X):
        epoch = epoch[np.newaxis, :, :]  # shape n_trials=1
        pred = pipe.predict(epoch)[0]
        is_correct = pred == y[i]
        correct += int(is_correct)
        print(f"epoch {i:02d}: [{pred}] [{y[i]}] {'True' if is_correct else 'False'}")

    acc = correct / len(y)
    print(f"Accuracy: {acc:.3f}")
    return acc

# --------------------------
# Choisir les runs selon l'experiment
# --------------------------
def get_runs_for_experiment(experiment):
    if experiment in [0, 1, 2, 3, 4, 5]:  # 6 types d'experiments
        runs_main = [6, 10]
        runs_pied = [14]
    else:
        runs_main = [6, 10]
        runs_pied = [14]
    return runs_main, runs_pied

# --------------------------
# Évaluation d'un sujet pour un experiment
# --------------------------
def evaluate_subject_experiment(subject, experiment, n_components=4):
    runs_main, runs_pied = get_runs_for_experiment(experiment)
    X, y = load_subject_data(subject, runs_main, runs_pied)

    pipe = Pipeline([
        ('csp', MyCSP(n_components=n_components)),
        ('scaler', StandardScaler()),
        ('lda', LinearDiscriminantAnalysis())
    ])

    scores = cross_val_score(pipe, X, y, cv=5)
    mean_acc = scores.mean()
    std_acc = scores.std()
    print(f"Subject {subject}, Experiment {experiment}: mean accuracy = {mean_acc:.3f}, std = {std_acc:.3f}")
    return mean_acc, std_acc

# --------------------------
# Évaluation complète
# --------------------------
def run_full_evaluation():
    all_accuracies = []
    for experiment in range(6):
        exp_accuracies = []
        for subject in range(1, 110):
            mean_acc, std_acc = evaluate_subject_experiment(subject, experiment)
            exp_accuracies.append(mean_acc)
            print(f"experiment {experiment}: subject {subject:03d}: accuracy = {mean_acc:.4f}")
        exp_mean = np.mean(exp_accuracies)
        all_accuracies.extend(exp_accuracies)
        print(f"experiment {experiment}: mean accuracy = {exp_mean:.4f}")

    print(f"Mean accuracy of 6 experiments: {np.mean(all_accuracies):.4f}")

# --------------------------
# Fonction main
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('subject', type=int, nargs='?', help='Subject ID, ex: 4')
    parser.add_argument('experiment', type=int, nargs='?', help='Experiment / run index')
    parser.add_argument('mode', choices=['train', 'predict'], nargs='?', help='Mode: train or predict')
    args = parser.parse_args()

    if args.subject is None or args.experiment is None or args.mode is None:
        print("Aucun argument fourni, on fait l'évaluation complète sur tous les sujets...")
        run_full_evaluation()
    else:
        runs_main, runs_pied = get_runs_for_experiment(args.experiment)
        if args.mode == 'train':
            train(args.subject, runs_main, runs_pied)
        else:
            predict(args.subject, runs_main, runs_pied)

# --------------------------
if __name__ == "__main__":
    main()
