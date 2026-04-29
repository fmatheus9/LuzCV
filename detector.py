"""
LuzCV - Detector de Luz Acesa sem Ninguem no Ambiente
======================================================
Tecnicas utilizadas 
  1. Conversao de espaco de cor BGR -> Grayscale (cv2.cvtColor)
  2. Calculo de luminancia media (cv2.mean)
  3. Gaussian Blur para reducao de ruido (cv2.GaussianBlur)
  4. Diferenca entre frames consecutivos (cv2.absdiff)
  5. Threshold binario (cv2.threshold)
  6. Dilatacao morfologica (cv2.dilate)
  7. Contagem de pixels brancos (np.count_nonzero)
"""

import cv2
import numpy as np
import time
from collections import deque

# ── Configuracoes ──────────────────────────────────────────────────────────────
LIMIAR_BRILHO    = 80    # 0-255: acima disso considera "luz acesa"
LIMIAR_MOVIMENTO = 3000  # pixels diferentes entre frames = ha movimento
DELAY_ALERTA     = 6     # segundos sem movimento para disparar alerta
JANELA_MEDIA     = 20    # tamanho do filtro de media movel do brilho

# Cores BGR
VERDE    = (60,  210,  80)
VERMELHO = (50,   50, 220)
AMARELO  = (0,  200, 240)
BRANCO   = (240, 240, 240)
CINZA    = (140, 140, 140)
ESCURO   = (30,   30,  40)


def calcular_brilho(frame_gray):
    """Luminancia media do frame usando cv2.mean."""
    return float(cv2.mean(frame_gray)[0])


def detectar_movimento(frame_atual_gray, frame_anterior_gray):
    """
    Detecta movimento comparando dois frames consecutivos.

    Passos (todos ensinados na aula de morfologias):
      1. cv2.absdiff      -> diferenca entre frames
      2. cv2.threshold    -> binariza pixels que mudaram
      3. cv2.dilate       -> conecta regioes e remove ruido pequeno
      4. np.count_nonzero -> conta pixels brancos (quantidade de mudanca)
    """
    diferenca = cv2.absdiff(frame_atual_gray, frame_anterior_gray)

    _, mascara = cv2.threshold(diferenca, 25, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mascara = cv2.dilate(mascara, kernel, iterations=3)

    pixels_movimento = int(np.count_nonzero(mascara))
    ha_movimento = pixels_movimento > LIMIAR_MOVIMENTO

    return ha_movimento, pixels_movimento, mascara


def desenhar_barra(frame, x, y, largura, altura, valor, maximo, cor, label):
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), ESCURO, -1)
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), CINZA, 1)
    fill = int((min(valor, maximo) / maximo) * largura)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + altura), cor, -1)
    cv2.putText(frame, f"{label}: {valor:.0f}",
                (x, y - 6), cv2.FONT_HERSHEY_PLAIN, 0.9, BRANCO, 1)


def desenhar_grafico(frame, historico, x, y, largura, altura, cor, limiar=None):
    if len(historico) < 2:
        return
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), ESCURO, -1)
    cv2.rectangle(frame, (x, y), (x + largura, y + altura), CINZA, 1)
    if limiar is not None:
        ly = y + altura - int((limiar / 255) * altura)
        cv2.line(frame, (x, ly), (x + largura, ly), AMARELO, 1)
        cv2.putText(frame, f"limiar {limiar}", (x + 4, ly - 3),
                    cv2.FONT_HERSHEY_PLAIN, 0.7, AMARELO, 1)
    pontos = list(historico)
    n = len(pontos)
    pts = []
    for i, v in enumerate(pontos):
        px2 = x + int(i * largura / (n - 1))
        py2 = y + altura - int((v / 255) * altura)
        py2 = max(y + 1, min(py2, y + altura - 1))
        pts.append((px2, py2))
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i + 1], cor, 1)
    cv2.putText(frame, "historico brilho", (x + 4, y + 12),
                cv2.FONT_HERSHEY_PLAIN, 0.7, CINZA, 1)


def desenhar_painel(frame, brilho, ha_movimento, pixels_mov,
                    luz_acesa, alerta, tempo_sem_mov, historico):
    h, w = frame.shape[:2]
    px = w - 265

    overlay = frame.copy()
    cv2.rectangle(overlay, (px - 10, 0), (w, h), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "LuzCV", (px, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, BRANCO, 1)
    cv2.putText(frame, "detector de luz acesa", (px, 46),
                cv2.FONT_HERSHEY_PLAIN, 0.85, CINZA, 1)
    cv2.line(frame, (px - 10, 54), (w - 4, 54), CINZA, 1)

    cor_luz = VERDE if luz_acesa else CINZA
    cv2.putText(frame, "LUZ ACESA" if luz_acesa else "LUZ APAGADA",
                (px, 76), cv2.FONT_HERSHEY_PLAIN, 1.2, cor_luz, 2)

    cor_mov = AMARELO if ha_movimento else CINZA
    cv2.putText(frame, "HA MOVIMENTO" if ha_movimento else "SEM MOVIMENTO",
                (px, 100), cv2.FONT_HERSHEY_PLAIN, 1.0, cor_mov, 1)

    desenhar_barra(frame, px, 118, 235, 13,
                   brilho, 255, VERDE, "brilho")
    desenhar_barra(frame, px, 148, 235, 13,
                   min(pixels_mov, 10000), 10000, AMARELO, "pixels mov")

    cv2.putText(frame, f"sem mov: {tempo_sem_mov:.1f}s / {DELAY_ALERTA}s",
                (px, 184), cv2.FONT_HERSHEY_PLAIN, 0.9, BRANCO, 1)

    desenhar_grafico(frame, historico, px, 196, 235, 80,
                     VERDE, limiar=LIMIAR_BRILHO)

    if alerta:
        cv2.rectangle(frame, (0, 0), (px - 15, h), VERMELHO, 4)
        ax, ay = 16, h - 88
        cv2.rectangle(frame, (ax - 6, ay - 6), (ax + 318, ay + 52), ESCURO, -1)
        cv2.rectangle(frame, (ax - 6, ay - 6), (ax + 318, ay + 52), VERMELHO, 2)
        cv2.putText(frame, "! LUZ ACESA SEM NINGUEM !",
                    (ax, ay + 14), cv2.FONT_HERSHEY_PLAIN, 1.1, VERMELHO, 2)
        cv2.putText(frame, "Considere apagar a luz.",
                    (ax, ay + 38), cv2.FONT_HERSHEY_PLAIN, 0.9, BRANCO, 1)

    cv2.putText(frame, "Q: sair  |  R: novo frame ref.",
                (px, h - 8), cv2.FONT_HERSHEY_PLAIN, 0.8, CINZA, 1)


def main(camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERRO] Nao foi possivel abrir a camera {camera_id}.")
        return

    print("LuzCV iniciado. Q para sair, R para resetar frame de referencia.")

    historico_brilho = deque(maxlen=200)
    tempo_sem_movimento = time.time()

    ret, frame_anterior = cap.read()
    if not ret:
        print("[ERRO] Falha na captura inicial.")
        return

    frame_anterior_gray = cv2.cvtColor(frame_anterior, cv2.COLOR_BGR2GRAY)
    frame_anterior_gray = cv2.GaussianBlur(frame_anterior_gray, (7, 7), 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Grayscale
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Gaussian Blur para reduzir ruido
        frame_gray_blur = cv2.GaussianBlur(frame_gray, (7, 7), 0)

        # 3. Calcular brilho medio
        brilho_bruto = calcular_brilho(frame_gray)
        historico_brilho.append(brilho_bruto)
        brilho_medio = sum(historico_brilho) / len(historico_brilho)

        # 4. Detectar movimento (absdiff + threshold + dilate)
        ha_mov, pixels_mov, mascara = detectar_movimento(
            frame_gray_blur, frame_anterior_gray
        )

        # 5. Atualizar frame anterior
        frame_anterior_gray = frame_gray_blur.copy()

        # 6. Avaliar luz
        luz_acesa = brilho_medio > LIMIAR_BRILHO

        # 7. Temporizador
        if ha_mov:
            tempo_sem_movimento = time.time()
        t_sem_mov = time.time() - tempo_sem_movimento

        alerta = luz_acesa and (t_sem_mov >= DELAY_ALERTA)

        # 8. Renderizar
        desenhar_painel(frame, brilho_medio, ha_mov, pixels_mov,
                        luz_acesa, alerta, t_sem_mov, historico_brilho)

        cv2.imshow("LuzCV - Detector de Luz Acesa", frame)
        cv2.imshow("Mascara de Movimento (threshold + dilatacao)", mascara)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif tecla == ord('r'):
            ret2, f = cap.read()
            if ret2:
                frame_anterior_gray = cv2.GaussianBlur(
                    cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (7, 7), 0
                )
            print("[INFO] Frame de referencia resetado.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--brilho", type=int, default=LIMIAR_BRILHO)
    parser.add_argument("--delay",  type=int, default=DELAY_ALERTA)
    args = parser.parse_args()
    LIMIAR_BRILHO = args.brilho
    DELAY_ALERTA  = args.delay
    main(args.camera)
