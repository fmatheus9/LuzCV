import cv2
import numpy as np
import time
from collections import deque

# ── Configuracoes ──────────────────────────────────────────────────────────────
LIMIAR_BRILHO    = 80    # 0-255: acima disso considera "luz acesa"
LIMIAR_MOVIMENTO = 3000  # pixels diferentes entre frames = ha movimento
DELAY_ALERTA     = 6     # segundos sem movimento para disparar alerta

# Cores BGR
VERDE    = (60,  210,  80)
VERMELHO = (50,   50, 220)
AMARELO  = (0,  200, 240)
BRANCO   = (240, 240, 240)
CINZA    = (140, 140, 140)
ESCURO   = (30,   30,  40)


def calcular_brilho(frame_gray):
    return float(cv2.mean(frame_gray)[0])


def detectar_movimento(frame_atual_gray, frame_anterior_gray):
    diferenca = cv2.absdiff(frame_atual_gray, frame_anterior_gray)
    _, mascara = cv2.threshold(diferenca, 25, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mascara = cv2.dilate(mascara, kernel, iterations=3)
    pixels_movimento = int(np.count_nonzero(mascara))
    ha_movimento = pixels_movimento > LIMIAR_MOVIMENTO
    return ha_movimento, mascara


def desenhar_info(frame, luz_acesa, ha_movimento, alerta):
    h, w = frame.shape[:2]

    # status da luz
    cor_luz = VERDE if luz_acesa else CINZA
    cv2.putText(frame, "LUZ ACESA" if luz_acesa else "LUZ APAGADA",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, cor_luz, 2)

    # status de movimento
    cor_mov = AMARELO if ha_movimento else CINZA
    cv2.putText(frame, "HA MOVIMENTO" if ha_movimento else "SEM MOVIMENTO",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, cor_mov, 2)

    # alerta
    if alerta:
        cv2.rectangle(frame, (0, 0), (w, h), VERMELHO, 6)
        cv2.putText(frame, "! LUZ ACESA SEM NINGUEM !",
                    (20, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, VERMELHO, 3)
        cv2.putText(frame, "Considere apagar a luz.",
                    (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BRANCO, 2)


def main(camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERRO] Nao foi possivel abrir a camera {camera_id}.")
        return

    print("LuzCV iniciado. Q para sair, R para resetar frame de referencia.")

    historico_brilho = deque(maxlen=20)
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

        # 2. Gaussian Blur
        frame_gray_blur = cv2.GaussianBlur(frame_gray, (7, 7), 0)

        # 3. Brilho medio
        historico_brilho.append(calcular_brilho(frame_gray))
        brilho_medio = sum(historico_brilho) / len(historico_brilho)

        # 4. Movimento: absdiff + threshold + dilate
        ha_mov, mascara = detectar_movimento(frame_gray_blur, frame_anterior_gray)

        # 5. Atualiza frame anterior
        frame_anterior_gray = frame_gray_blur.copy()

        # 6. Avalia luz e alerta
        luz_acesa = brilho_medio > LIMIAR_BRILHO
        if ha_mov:
            tempo_sem_movimento = time.time()
        t_sem_mov = time.time() - tempo_sem_movimento
        alerta = luz_acesa and (t_sem_mov >= DELAY_ALERTA)

        # 7. Renderiza
        desenhar_info(frame, luz_acesa, ha_mov, alerta)

        cv2.imshow("LuzCV - Detector de Luz Acesa", frame)
        cv2.imshow("Mascara de Movimento", mascara)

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
