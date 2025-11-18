import matplotlib.pyplot as plt
import numpy as np
import random

# definição da matriz ORIGINAL
matriz = [
    ['S', '.', 'z', '.', 'p', 'p'],
    ['.', '.', '.', '.', 'z', 'p'],
    ['.', 'z', '.', '.', '.', '.'],
    ['.', 'p', 'z', '.', '.', '.'],
    ['.', 'z', 'p', '.', 'z', 'p'],
    ['*', 'z', 'z', '.', 'p', 'p'],
]

TOTAL_TENTATIVAS = 10000 

q_table = np.zeros((6, 6, 4)) 

alpha = 0.1      
gamma = 0.9      

caminho_final = []

def ehValido(L, C):
    return 0 <= L < 6 and 0 <= C < 6

def pegar_recompensa(L, C, grid_atual):
    item = grid_atual[L][C]
    if item == 'p': return 50   # recompensa presente aumentada
    if item == 'z': return -100 # zumbi
    if item == '.': return -0.1 # caminho vazio
    if item == '*': return 0.0 # saida
    return -0.1                 # Inicio

def treinar():
    start_L, start_C = 0, 0 

    for tentativa in range(TOTAL_TENTATIVAS):
        L, C = start_L, start_C
        fim_de_jogo = False
        passos = 0
        
        # copia do mapa para futura remocao dos presentes coletados
        grid_atual = [linha[:] for linha in matriz]

        # epsilon dinamico, aumentando a probabilidade de explorar caminho aleatorio no inicio
        epsilon = max(0.01, 1.0 - (tentativa / (TOTAL_TENTATIVAS * 0.9)))

        while not fim_de_jogo and passos < 100:
            passos += 1 

            if random.uniform(0, 1) < epsilon:
                acao = random.randint(0, 3) 
            else:
                acao = np.argmax(q_table[L][C]) 

            dL, dC = 0, 0
            if acao == 0: dL = -1
            elif acao == 1: dL = 1
            elif acao == 2: dC = -1
            elif acao == 3: dC = 1
            
            novo_L, novo_C = L + dL, C + dC

            if not ehValido(novo_L, novo_C):
                novo_L, novo_C = L, C
                recompensa = -10
            else:
                # grid_atual que pode ter presentes removidos
                recompensa = pegar_recompensa(novo_L, novo_C, grid_atual)

            # consumo de presente
            if ehValido(novo_L, novo_C) and grid_atual[novo_L][novo_C] == 'p':
                grid_atual[novo_L][novo_C] = '.' 

            antigo_q = q_table[L][C][acao]
            max_futuro = np.max(q_table[novo_L][novo_C])
            novo_q = antigo_q + alpha * (recompensa + gamma * max_futuro - antigo_q)
            q_table[L][C][acao] = novo_q

            L, C = novo_L, novo_C

            # reinicio ao morrer
            if grid_atual[L][C] == 'z':
                fim_de_jogo = True
            
            if tentativa == TOTAL_TENTATIVAS - 1:
                caminho_final.append((L, C))
                if grid_atual[L][C] == 'z': break


def mostrar_resultado():
    grid_img = np.ones((6, 6, 3)) * 0.7
    cores = {'S':(0,0,1), '.':(1,1,1), 'z':(1,0,0), 'p':(0,1,0), '*':(1,0,1)}

    for i in range(6):
        for j in range(6):
            grid_img[i, j] = cores[matriz[i][j]]
    
    for (l, c) in caminho_final:
        # desenha o caminho em amarelo
        if matriz[l][c] == 'p': # se for presente
            grid_img[l, c] = (0.8, 0.8, 0) # Amarelo escuro
        elif matriz[l][c] == '.':
            grid_img[l, c] = (1, 1, 0) # Amarelo claro

    plt.imshow(grid_img)
    plt.grid(True, color="black")
    plt.title(f"Caminho aprendido após {TOTAL_TENTATIVAS} tentativas")
    plt.show()

if __name__ == "__main__":
    print("Treinando robô...")
    treinar()
    print(f"Treinamento de {TOTAL_TENTATIVAS} episódios concluído!")
    mostrar_resultado()