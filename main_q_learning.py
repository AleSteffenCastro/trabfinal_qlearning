import matplotlib.pyplot as plt
import numpy as np
import random

# definição da matriz
matriz = [
    ['S', '.', 'z', '.', 'p', 'p'],
    ['.', '.', '.', '.', 'z', 'p'],
    ['.', 'z', '.', '.', '.', '.'],
    ['.', 'p', 'z', '.', '.', '.'],
    ['.', 'z', 'p', '.', 'z', 'p'],
    ['.', 'z', 'z', '.', 'p', 'p'],
]

# range de treinamento
TOTAL_TENTATIVAS = 10000

q_table = np.zeros((6, 6, 4)) 

alpha = 0.1      # taxa de aprendizado
gamma = 0.9      # valorizaçao de movimento futuro

caminho_final = []

def ehValido(L, C):
    return 0 <= L < 6 and 0 <= C < 6

def pegar_recompensa(L, C):
    item = matriz[L][C]
    if item == 'p': return 50   # presente
    if item == 'z': return -100 # zumbi 
    if item == '.': return -0.1 # caminho azio
    return -0.1                 # Ponto de partida 

def treinar():
    start_L, start_C = 0, 0 

    for tentativa in range(TOTAL_TENTATIVAS):
        L, C = start_L, start_C
        fim_de_jogo = False
        passos = 0 

        epsilon = max(0.01, 1.0 - (tentativa / (TOTAL_TENTATIVAS * 0.8)))

        while not fim_de_jogo and passos < 50:
            passos += 1 

            if random.uniform(0, 1) < epsilon:
                acao = random.randint(0, 3) # escolha aleatoria
            else:
                acao = np.argmax(q_table[L][C]) # escolha da melhor conhecida

            # define para onde vai baseado na ação (0=Cima, 1=Baixo...)
            dL, dC = 0, 0
            if acao == 0: dL = -1
            elif acao == 1: dL = 1
            elif acao == 2: dC = -1
            elif acao == 3: dC = 1
            
            novo_L, novo_C = L + dL, C + dC

            # se bateu na parede, volta pro mesmo lugar e pune
            if not ehValido(novo_L, novo_C):
                novo_L, novo_C = L, C
                recompensa = -10
            else:
                recompensa = pegar_recompensa(novo_L, novo_C)

            # nota antiga
            antigo_q = q_table[L][C][acao]
            
            # melhor nota possível do próximo passo
            max_futuro = np.max(q_table[novo_L][novo_C])
            
            # Nota Atual + Aprendizado * (Realidade - Expectativa)
            novo_q = antigo_q + alpha * (recompensa + gamma * max_futuro - antigo_q)
            q_table[L][C][acao] = novo_q

            L, C = novo_L, novo_C

            # reinicia ao morrer
            if matriz[L][C] == 'z':
                fim_de_jogo = True
            
            # salva o caminho pra desenhar na ultima tentativa
            if tentativa == TOTAL_TENTATIVAS - 1:
                caminho_final.append((L, C))
                if matriz[L][C] == 'z': break


def mostrar_resultado():
    grid_img = np.ones((6, 6, 3)) * 0.7
    cores = {'S':(0,0,1), '.':(1,1,1), 'z':(1,0,0), 'p':(0,1,0)}

    for i in range(6):
        for j in range(6):
            grid_img[i, j] = cores[matriz[i][j]]
    
    # caminho aprendido pintado em amarelo
    for (l, c) in caminho_final:
        if matriz[l][c] == '.':
             grid_img[l, c] = (1, 1, 0)
        elif matriz[l][c] == 'p': # mistura cor se presente
             grid_img[l, c] = (0.5, 1, 0)

    plt.imshow(grid_img)
    plt.grid(True, color="black")
    plt.title(f"Caminho aprendido após {TOTAL_TENTATIVAS} tentativas")
    plt.show()

if __name__ == "__main__":
    print("Treinando robô...")
    treinar()
    print(f"Treinamento de {TOTAL_TENTATIVAS} episódios concluído!")
    print("Mostrando melhor caminho...")
    mostrar_resultado()