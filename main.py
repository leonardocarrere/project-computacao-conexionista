import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data():
    cols = ['variance', 'skewness', 'curtosis', 'entropy', 'class']
    df = pd.read_csv('data_banknote_authentication.txt', names=cols)
    
    data = np.array(df)
    np.random.seed(42) # Semente para reprodutibilidade
    np.random.shuffle(data)
    
    m, n = data.shape
    split = int(m * 0.8) # 80% Treino, 20% Teste
    
    data_train = data[:split].T
    Y_train = data_train[-1].astype(int)
    X_train = data_train[0:n-1]
    
    data_test = data[split:].T
    Y_test = data_test[-1].astype(int)
    X_test = data_test[0:n-1]
    
    return X_train, Y_train, X_test, Y_test


def ReLU(Z):
    return np.maximum(Z, 0)

def softmax(Z):
    A = np.exp(Z) / sum(np.exp(Z))
    return A

def ReLU_deriv(Z):
    return Z > 0

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T

def compute_loss(Y, A2):
    m = Y.size
    one_hot_Y = one_hot(Y)
    epsilon = 1e-15
    loss = -np.sum(one_hot_Y * np.log(A2 + epsilon)) / m
    return loss


def get_predictions(A2):
    return np.argmax(A2, 0)

def compute_confusion_matrix(Y_true, Y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(Y_true, Y_pred):
        cm[t, p] += 1
    return cm

def compute_metrics(cm):
    TN, FP = cm[0, 0], cm[0, 1]
    FN, TP = cm[1, 0], cm[1, 1]
    
    accuracy = (TP + TN) / np.sum(cm)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return accuracy, precision, recall, f1


def init_params():
    W1 = np.random.rand(8, 4) - 0.5
    b1 = np.random.rand(8, 1) - 0.5
    W2 = np.random.rand(2, 8) - 0.5
    b2 = np.random.rand(2, 1) - 0.5
    return W1, b1, W2, b2

def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * dZ2.dot(A1.T)
    db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)
    
    dZ1 = W2.T.dot(dZ2) * ReLU_deriv(Z1)
    dW1 = 1 / m * dZ1.dot(X.T)
    db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)
    
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2

def gradient_descent(X, Y, alpha, iterations):
    W1, b1, W2, b2 = init_params()
    loss_history = []
    
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        
        loss = compute_loss(Y, A2)
        loss_history.append(loss)
        
        if i % 100 == 0:
            print(f"Época {i} | Loss: {loss:.4f}")
            
    return W1, b1, W2, b2, loss_history


if __name__ == "__main__":
    print("Carregando e dividindo dados...")
    X_train, Y_train, X_test, Y_test = load_data()
    
    print("\nIniciando treinamento da Rede Neural...")
    epocas = 500
    taxa_aprendizado = 0.001
    W1, b1, W2, b2, loss_history = gradient_descent(X_train, Y_train, taxa_aprendizado, epocas)
    
    print("\nAvaliando no conjunto de teste...")
    _, _, _, A2_test = forward_prop(W1, b1, W2, b2, X_test)
    Y_pred = get_predictions(A2_test)

    cm = compute_confusion_matrix(Y_test, Y_pred)
    acc, prec, rec, f1 = compute_metrics(cm)
    
    print("\nResultados Finais:")
    print(f"Acurácia:  {acc:.4f}")
    print(f"Precisão:  {prec:.4f}")
    print(f"Revocação: {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # ------------------------------------------
    # Plot 1: Curva de Loss
    # ------------------------------------------
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, color='red')
    plt.title("Curva de Erro (Loss) por Época")
    plt.xlabel("Épocas")
    plt.ylabel("Categorical Cross-Entropy Loss")
    plt.grid(True)
    
    # ------------------------------------------
    # Plot 2: Matriz de Confusão
    # ------------------------------------------
    plt.subplot(1, 2, 2)
    cax = plt.matshow(cm, cmap=plt.cm.Blues, fignum=0)
    plt.colorbar(cax)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), va='center', ha='center', color='black')
    plt.title("Matriz de Confusão", pad=20)
    plt.xlabel("Classe Predita")
    plt.ylabel("Classe Real")
    
    plt.tight_layout()
    plt.show()