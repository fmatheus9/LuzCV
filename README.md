# 💡 LuzCV — Detector de Luz Acesa sem Ninguém

> Aplicação de **Visão Computacional** que monitora um ambiente via webcam e emite um alerta quando a luz está acesa mas não há ninguém no cômodo — ajudando a economizar energia elétrica no dia a dia.

---

## 📋 Descrição do Projeto

É muito comum deixar a luz acesa em um cômodo e sair sem perceber. O **LuzCV** resolve esse problema usando a câmera do computador para monitorar o ambiente em tempo real, sem nenhum sensor físico.

O sistema analisa dois fatores simultaneamente:

1. **Brilho do ambiente** — detecta se a luz está acesa calculando a luminância média do frame em escala de cinza.
2. **Presença de movimento** — detecta se há alguém no cômodo comparando frames consecutivos da câmera.

Quando a luz está acesa **e** nenhum movimento é detectado por mais de N segundos, um alerta visual é exibido na tela.

---

## 🎯 Problema do Cotidiano Resolvido

- Redução do desperdício de energia elétrica
- Lembrete visual para apagar luzes esquecidas
- Monitoramento passivo sem nenhuma interação necessária

---

## 🖥️ Demonstração

### Estado normal — luz acesa com movimento detectado
![Estado normal](docs/estado_normal.png)

### Alerta disparado — luz acesa sem ninguém
![Alerta](docs/alerta.png)

### Vídeo de funcionamento
[▶ Assista ao vídeo de demonstração](docs/demo.mp4)

---

## 🔧 Técnicas de Visão Computacional Utilizadas

Todas as técnicas são **algoritmos clássicos de Visão Computacional**, sem uso de Inteligência Artificial ou redes neurais.

### 1. Conversão de Espaço de Cor — BGR → Grayscale

```python
frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
```

Converte o frame colorido para escala de cinza. Como a percepção de brilho não depende de cor, essa conversão simplifica o cálculo de luminância e melhora a performance do algoritmo.

### 2. Cálculo de Luminância Média

```python
brilho = cv2.mean(frame_gray)[0]  # valor entre 0 e 255
```

Calcula a média aritmética de todos os pixels do frame em escala de cinza. Um valor alto indica ambiente iluminado; um valor baixo indica ambiente escuro. Um filtro de média móvel é aplicado sobre os últimos N valores para estabilizar a leitura.

### 3. Gaussian Blur — Redução de Ruído

```python
frame_blur = cv2.GaussianBlur(frame_gray, (7, 7), 0)
```

Aplica desfoque gaussiano antes de comparar os frames. Isso elimina variações de pixel causadas por ruído da câmera, evitando falsos positivos de movimento.

### 4. Diferença entre Frames — cv2.absdiff

```python
diferenca = cv2.absdiff(frame_atual, frame_anterior)
```

Compara o frame atual com o frame anterior pixel a pixel. Pixels que mudaram de valor indicam que houve movimento na cena.

### 5. Threshold Binário

```python
_, mascara = cv2.threshold(diferenca, 25, 255, cv2.THRESH_BINARY)
```

Binariza a imagem de diferença: pixels com mudança maior que 25 viram branco (255), o restante vira preto (0). Assim, apenas regiões com movimento significativo ficam visíveis.

### 6. Dilatação Morfológica

```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
mascara = cv2.dilate(mascara, kernel, iterations=3)
```

Expande as regiões brancas da máscara, conectando pixels isolados e preenchendo pequenos buracos. Torna a detecção de movimento mais robusta.

### 7. Contagem de Pixels — Decisão de Movimento

```python
pixels_movimento = np.count_nonzero(mascara)
ha_movimento = pixels_movimento > LIMIAR_MOVIMENTO
```

Conta os pixels brancos na máscara binarizada. Se o total ultrapassar o limiar configurado, o sistema considera que há movimento no ambiente.

---

## 📐 Fluxo do Algoritmo

```
Frame da câmera
      │
      ├──► cvtColor (BGR → Grayscale)
      │         │
      │         ├──► cv2.mean ──► brilho_medio ──► luz_acesa?
      │         │
      │         └──► GaussianBlur
      │                   │
      │              cv2.absdiff (frame atual - frame anterior)
      │                   │
      │              cv2.threshold (binariza diferença)
      │                   │
      │              cv2.dilate (morfologia)
      │                   │
      │              count_nonzero ──► ha_movimento?
      │
      └──► luz_acesa AND NOT ha_movimento por N segundos
                          │
                    ALERTA VISUAL
```

---

### Controles durante a execução

| Tecla | Ação |
|-------|------|
| `Q` | Encerrar o programa |
| `R` | Resetar o frame de referência |

---

## 🗂️ Estrutura do Projeto

```
luz-detector/
├── detector.py      # Código principal
├── README.md        # Este arquivo
└── docs/
    ├── estado_normal.png
    ├── alerta.png
    └── demo.mp4
```

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Python | 3.10+ | Linguagem principal |
| OpenCV | 4.8+ | Processamento de imagem e vídeo |
| NumPy | 1.24+ | Operações matriciais sobre pixels |
