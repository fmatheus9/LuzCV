# 💡 LuzCV — Detector de Luz Acesa sem Ninguém

> Aplicação de **Visão Computacional** que monitora um ambiente via webcam e emite um alerta quando a luz está acesa mas não há ninguém no cômodo — ajudando a economizar energia elétrica.

---

## 📋 Descrição do Projeto

É muito comum chegar em casa e encontrar a luz do quarto, banheiro ou escritório acesa sem ninguém dentro. O **LuzCV** resolve esse problema cotidiano usando a câmera do computador para monitorar o ambiente em tempo real.

O sistema analisa dois fatores simultaneamente:

1. **Brilho do ambiente** — detecta se a luz está acesa calculando a luminância média do frame.
2. **Presença de movimento** — detecta se há alguém no cômodo usando subtração de fundo adaptativa.

Quando a luz está acesa **e** nenhum movimento é detectado por mais de N segundos, um alerta visual é exibido na tela.

---

## 🎯 Problema do Cotidiano Resolvido

- Redução do desperdício de energia elétrica
- Lembrete visual para apagar luzes esquecidas
- Monitoramento passivo sem nenhuma interação necessária

---

## 🖥️ Demonstração

### Estado normal — luz acesa com movimento detectado
![Estado normal](docs\estadonormal.png)

### Apagado — luz apagada sem movimento detectado
![apagado](docs\apagado.png)

### Alerta disparado — luz acesa sem ninguém
![Alerta](docs\alerta.png)

### Vídeo de funcionamento
[▶ Assista ao vídeo de demonstração](docs/demo.mp4)

---

## 🔧 Técnicas de Visão Computacional Utilizadas

Todas as técnicas são **algoritmos clássicos**, sem uso de Inteligência Artificial ou redes neurais.

### 1. Conversão de Espaço de Cor (BGR → Grayscale)
```
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
```
Converte o frame colorido para escala de cinza. Como a percepção de brilho não depende de cor, essa conversão simplifica o cálculo de luminância e reduz o custo computacional.

### 2. Cálculo de Luminância Média
```
brilho = cv2.mean(gray)[0]   # valor entre 0 e 255
```
Calcula a média aritmética de todos os pixels do frame em escala de cinza. Um valor alto indica ambiente iluminado; um valor baixo indica ambiente escuro. Simples, rápido e eficaz.

### 3. Filtro de Média Móvel
```
historico.append(brilho_bruto)
brilho_suavizado = sum(historico) / len(historico)
```
Mantém um histórico dos últimos N valores de brilho e calcula a média. Isso evita que variações momentâneas (como alguém passando na frente da janela) causem falsos alertas.

### 4. Subtração de Fundo Adaptativa — MOG2
```
subtrator = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40)
fgmask = subtrator.apply(frame)
```
O algoritmo **Mixture of Gaussians v2 (MOG2)** modela o fundo da cena com uma mistura de distribuições gaussianas. Para cada pixel, ele decide se pertence ao fundo (aprendido) ou ao primeiro plano (movimento). O modelo se adapta automaticamente a mudanças lentas no ambiente (ex: variação de luz natural).

### 5. Operações Morfológicas
```
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.dilate(fgmask, kernel, iterations=2)
```
A **dilatação** expande as regiões brancas da máscara de movimento, conectando pixels isolados e eliminando pequenos buracos causados por ruído. Isso torna a detecção de movimento mais robusta.

### 6. Threshold Binário
```
_, mask_bin = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
pixels_movimento = np.count_nonzero(mask_bin)
```
Binariza a máscara de movimento: pixels acima de 200 viram branco (255), o restante vira preto (0). Em seguida, conta os pixels brancos — se o total ultrapassar um limiar, considera que há movimento.

---

### Controles durante a execução
| Tecla | Ação |
|-------|------|
| `Q` | Encerrar o programa |
| `R` | Resetar o modelo de fundo (útil ao mudar o ambiente) |

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Python | 3.10+ | Linguagem principal |
| OpenCV | 4.8+ | Processamento de imagem e vídeo |
| NumPy | 1.24+ | Operações matriciais sobre pixels |

---

## 📐 Fluxo do Algoritmo

```
Frame da câmera
      │
      ▼
Converter para Grayscale
      │
      ├──► Calcular brilho médio ──► Filtro de média móvel ──► luz_acesa?
      │
      └──► MOG2 (subtração de fundo) ──► Dilatação ──► Threshold ──► ha_movimento?
                                                                            │
                                              luz_acesa AND NOT ha_movimento por Ns
                                                                            │
                                                                      ALERTA VISUAL
```
