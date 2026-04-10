// FaceValidation.tsx
// Dependência: npm install @vladmandic/face-api
// Tipos já incluídos no pacote @vladmandic/face-api
//
// Uso:
//   import FaceValidation from './FaceValidation';
//   <FaceValidation />

import React, { useEffect, useRef, useState } from 'react';
import * as faceapi from '@vladmandic/face-api';

// Modelos carregados via CDN (jsDelivr)
const MODEL_URL =
  'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@latest/model/';

// ─── Tipos ───────────────────────────────────────────────────────────────────

interface Validations {
  faceDetected:    boolean;
  faceClose:       boolean;
  faceCentered:    boolean;
  lookingStraight: boolean;
}

interface Region {
  x: number;
  y: number;
  w: number;
  h: number;
}

// ─── Utilitários de validação ────────────────────────────────────────────────

/**
 * Verifica se o rosto está centralizado no frame.
 * Tolerância: 20% da largura/altura do vídeo em cada eixo.
 */
function checkFaceCentered(
  box: faceapi.Box,
  videoWidth: number,
  videoHeight: number
): boolean {
  const faceCenterX = box.x + box.width / 2;
  const faceCenterY = box.y + box.height / 2;
  const toleranceX = videoWidth * 0.2;
  const toleranceY = videoHeight * 0.2;
  return (
    Math.abs(faceCenterX - videoWidth / 2) < toleranceX &&
    Math.abs(faceCenterY - videoHeight / 2) < toleranceY
  );
}

/**
 * Verifica se o rosto está próximo o suficiente da câmera.
 * O rosto deve ocupar pelo menos 35% da largura do frame.
 * Threshold ajustável via MIN_FACE_WIDTH_RATIO.
 */
const MIN_FACE_WIDTH_RATIO = 0.35; // 35% da largura do frame

function checkFaceClose(box: faceapi.Box, videoWidth: number): boolean {
  return box.width / videoWidth >= MIN_FACE_WIDTH_RATIO;
}

/**
 * Verifica se o rosto está de frente para a câmera com três verificações
 * independentes: Yaw, Pitch e Roll.
 *
 * ── Yaw (rotação horizontal, virar cabeça p/ lado) ──────────────────────
 *   Usa dois verificadores combinados:
 *   1. Nariz (30) centrado entre cantos externos dos olhos (36, 45) → razão ≈ 0.5 ±0.10
 *   2. Simetria dos cantos da boca (48, 54) em relação à base do nariz (33)
 *
 * ── Pitch (inclinação vertical, olhar p/ cima/baixo) ────────────────────
 *   Nariz (30) deve estar entre 28% e 60% da distância olhos→queixo (8).
 *   Tolerância mais apertada que a versão anterior.
 *
 * ── Roll (inclinação lateral, cabeça tombada p/ ombro) ──────────────────
 *   Ângulo da linha entre os centros dos olhos deve ser < ±12°.
 *   Detecta quando a pessoa inclina a cabeça sem virar.
 *
 * Landmarks do modelo 68 pontos:
 *   8  = queixo       27–35 = nariz     30 = ponta do nariz   33 = base do nariz
 *   36 = canto ext. olho esq.           45 = canto ext. olho dir.
 *   39 = canto int. olho esq.           42 = canto int. olho dir.
 *   36–41 = olho esq. (6 pts)           42–47 = olho dir. (6 pts)
 *   48 = canto esq. da boca             54 = canto dir. da boca
 */
const YAW_TOLERANCE   = 0.10; // ±10% em torno de 0.5 (era 0.15)
const PITCH_MIN       = 0.28; // nariz acima de 28% → olhando muito p/ baixo
const PITCH_MAX       = 0.60; // nariz abaixo de 60% → olhando muito p/ cima
const ROLL_MAX_DEG    = 12;   // inclinação lateral máxima em graus
const MOUTH_YAW_TOL   = 0.12; // tolerância de simetria da boca

function checkLookingStraight(landmarks: faceapi.FaceLandmarks68): boolean {
  const p = landmarks.positions;

  // Centros dos olhos (média dos 6 pontos de cada olho)
  const leftEye = {
    x: (p[36].x + p[37].x + p[38].x + p[39].x + p[40].x + p[41].x) / 6,
    y: (p[36].y + p[37].y + p[38].y + p[39].y + p[40].y + p[41].y) / 6,
  };
  const rightEye = {
    x: (p[42].x + p[43].x + p[44].x + p[45].x + p[46].x + p[47].x) / 6,
    y: (p[42].y + p[43].y + p[44].y + p[45].y + p[46].y + p[47].y) / 6,
  };

  const noseTip       = p[30];
  const noseBase      = p[33]; // base do nariz (entre narinas)
  const leftEyeOuter  = p[36];
  const rightEyeOuter = p[45];
  const chin          = p[8];
  const mouthLeft     = p[48];
  const mouthRight    = p[54];

  // ── Roll: ângulo da linha entre os centros dos olhos ────────────────────
  const eyeDeltaX = rightEye.x - leftEye.x;
  const eyeDeltaY = rightEye.y - leftEye.y;
  const rollAngleDeg = Math.abs(Math.atan2(eyeDeltaY, eyeDeltaX) * (180 / Math.PI));
  const rollOk = rollAngleDeg < ROLL_MAX_DEG;

  // ── Yaw check 1: nariz centrado entre cantos externos dos olhos ─────────
  const eyeSpanX = rightEyeOuter.x - leftEyeOuter.x;
  if (eyeSpanX <= 0) return false;
  const noseRatioX = (noseTip.x - leftEyeOuter.x) / eyeSpanX;
  const yawNoseOk = Math.abs(noseRatioX - 0.5) < YAW_TOLERANCE;

  // ── Yaw check 2: simetria dos cantos da boca em relação à base do nariz ─
  const mouthSpanX = mouthRight.x - mouthLeft.x;
  const mouthRatioX = mouthSpanX > 0
    ? (noseBase.x - mouthLeft.x) / mouthSpanX
    : 0.5;
  const yawMouthOk = Math.abs(mouthRatioX - 0.5) < MOUTH_YAW_TOL;

  const yawOk = yawNoseOk && yawMouthOk;

  // ── Pitch: posição vertical do nariz entre olhos e queixo ───────────────
  const eyeMidY   = (leftEye.y + rightEye.y) / 2;
  const faceHeight = chin.y - eyeMidY;
  if (faceHeight <= 0) return false;
  const noseRatioY = (noseTip.y - eyeMidY) / faceHeight;
  const pitchOk = noseRatioY > PITCH_MIN && noseRatioY < PITCH_MAX;

  return rollOk && yawOk && pitchOk;
}

/**
 * Estima a ausência de chapéu analisando os pixels acima da sobrancelha.
 * Se mais de 30% dos pixels nessa região forem escuros (brilho < 200),
 * assume-se que há um chapéu ou objeto cobrindo a cabeça.
 */
function checkNoHat(
  landmarks: faceapi.FaceLandmarks68,
  video: HTMLVideoElement,
  canvasWidth: number,
  canvasHeight: number
): boolean {
  const eyebrowPoints = landmarks.positions.slice(17, 27);
  const foreheadY = Math.min(...eyebrowPoints.map((p) => p.y));
  const leftX = Math.min(...eyebrowPoints.map((p) => p.x));
  const rightX = Math.max(...eyebrowPoints.map((p) => p.x));

  const checkY = Math.max(0, foreheadY - 60);
  const checkH = Math.max(1, foreheadY - checkY);
  const checkW = Math.max(1, rightX - leftX);

  const offscreen = document.createElement('canvas');
  offscreen.width = canvasWidth;
  offscreen.height = canvasHeight;
  const ctx = offscreen.getContext('2d') as CanvasRenderingContext2D;
  ctx.drawImage(video, 0, 0, canvasWidth, canvasHeight);

  const imageData = ctx.getImageData(leftX, checkY, checkW, checkH);
  const pixels = imageData.data;

  let darkCount = 0;
  const total = pixels.length / 4;

  for (let i = 0; i < pixels.length; i += 4) {
    const brightness = (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3;
    if (brightness < 200) darkCount++;
  }

  return darkCount / total < 0.3; // menos de 30% escuro = sem chapéu
}

/**
 * Verifica se o fundo (área fora do rosto) é predominantemente branco.
 * Amostras quatro regiões ao redor do bounding box do rosto.
 * Retorna true se mais de 70% dos pixels dessas regiões forem claros (brilho > 200).
 */
function checkWhiteBackground(
  video: HTMLVideoElement,
  box: faceapi.Box,
  canvasWidth: number,
  canvasHeight: number
): boolean {
  const margin = 20;
  const offscreen = document.createElement('canvas');
  offscreen.width = canvasWidth;
  offscreen.height = canvasHeight;
  const ctx = offscreen.getContext('2d') as CanvasRenderingContext2D;
  ctx.drawImage(video, 0, 0, canvasWidth, canvasHeight);

  const regions: Region[] = [
    { x: 0,                          y: 0, w: Math.max(1, box.x - margin),                           h: canvasHeight },
    { x: box.x + box.width + margin, y: 0, w: Math.max(1, canvasWidth - box.x - box.width - margin),  h: canvasHeight },
    { x: box.x,                      y: 0, w: box.width,                                              h: Math.max(1, box.y - margin) },
    { x: box.x,                      y: box.y + box.height + margin, w: box.width,                    h: Math.max(1, canvasHeight - box.y - box.height - margin) },
  ];

  let brightPixels = 0;
  let totalPixels = 0;

  for (const r of regions) {
    if (r.w <= 0 || r.h <= 0 || r.x < 0 || r.y < 0) continue;
    const data = ctx.getImageData(r.x, r.y, r.w, r.h).data;
    for (let i = 0; i < data.length; i += 4) {
      const brightness = (data[i] + data[i + 1] + data[i + 2]) / 3;
      if (brightness > 200) brightPixels++;
      totalPixels++;
    }
  }

  return totalPixels > 0 && brightPixels / totalPixels > 0.7;
}

// ─── Sistema de prioridade ────────────────────────────────────────────────────

/**
 * Ordem de prioridade das validações.
 * Apenas a primeira que falhar será exibida e narrada por áudio.
 */
const VALIDATION_PRIORITY: (keyof Validations)[] = [
  'faceDetected',
  'faceClose',
  'faceCentered',
  'lookingStraight',
];

const INITIAL_VALIDATIONS: Validations = {
  faceDetected:    false,
  faceClose:       false,
  faceCentered:    false,
  lookingStraight: false,
};

const LABELS: Record<keyof Validations, string> = {
  faceDetected:    'Rosto detectado',
  faceClose:       'Rosto próximo da câmera',
  faceCentered:    'Rosto centralizado',
  lookingStraight: 'Olhando de frente',
};

const AUDIO_MESSAGES: Record<keyof Validations, string> = {
  faceDetected:    'Nenhum rosto detectado. Aproxime-se da câmera.',
  faceClose:       'Aproxime mais o rosto da câmera.',
  faceCentered:    'Centralize seu rosto no quadro.',
  lookingStraight: 'Olhe diretamente para a câmera, sem inclinar ou virar a cabeça.',
};

/** Retorna a primeira validação que falhou na ordem de prioridade, ou null se todas passaram. */
function getPriorityFailure(validations: Validations): keyof Validations | null {
  return VALIDATION_PRIORITY.find((key) => !validations[key]) ?? null;
}

// ─── Utilitário de Text-to-Speech ─────────────────────────────────────────────

function speak(text: string): void {
  if (!('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = 'pt-BR';
  utterance.rate = 0.95;
  utterance.pitch = 1;
  window.speechSynthesis.speak(utterance);
}

// ─── Sub-componentes ──────────────────────────────────────────────────────────

/** Badge da validação de maior prioridade — exibido sobre a câmera. */
function PriorityBadge({ failKey, allValid }: {
  failKey: keyof Validations | null;
  allValid: boolean;
}): React.JSX.Element {
  const isOk = allValid || failKey === null;
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 8,
        padding: '8px 14px',
        borderRadius: 24,
        backgroundColor: isOk ? 'rgba(6,95,70,0.88)' : 'rgba(153,27,27,0.88)',
        color: '#fff',
        fontWeight: 600,
        fontSize: 14,
        backdropFilter: 'blur(4px)',
        transition: 'background-color 0.3s',
        maxWidth: '100%',
        boxSizing: 'border-box' as const,
      }}
    >
      <span style={{ fontSize: 16, flexShrink: 0 }}>{isOk ? '✅' : '❌'}</span>
      <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
        {isOk ? 'Todas as validações aprovadas!' : LABELS[failKey!]}
      </span>
    </div>
  );
}

/** Botão de áudio circular. */
function AudioButton({ onClick, isSpeaking }: {
  onClick: () => void;
  isSpeaking: boolean;
}): React.JSX.Element {
  return (
    <button
      onClick={onClick}
      title="Ouvir instrução"
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        width: 40,
        height: 40,
        borderRadius: '50%',
        border: 'none',
        cursor: 'pointer',
        flexShrink: 0,
        backgroundColor: isSpeaking ? '#059669' : 'rgba(255,255,255,0.85)',
        color: isSpeaking ? '#fff' : '#374151',
        fontSize: 18,
        backdropFilter: 'blur(4px)',
        transition: 'background-color 0.2s, transform 0.15s',
        transform: isSpeaking ? 'scale(1.12)' : 'scale(1)',
        boxShadow: '0 2px 6px rgba(0,0,0,0.18)',
      }}
    >
      {isSpeaking ? '🔊' : '🔈'}
    </button>
  );
}

// ─── Componente principal ─────────────────────────────────────────────────────

export default function FaceValidation(): React.JSX.Element {
  const videoRef    = useRef<HTMLVideoElement>(null);
  const canvasRef   = useRef<HTMLCanvasElement>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const [modelsLoaded, setModelsLoaded] = useState<boolean>(false);
  const [status,       setStatus]       = useState<string>('Carregando modelos de IA...');
  const [validations,  setValidations]  = useState<Validations>(INITIAL_VALIDATIONS);
  const [allValid,     setAllValid]     = useState<boolean>(false);
  const [isSpeaking,   setIsSpeaking]   = useState<boolean>(false);

  const failKey = getPriorityFailure(validations);

  // 1. Carregar modelos ao montar
  useEffect(() => {
    (async () => {
      try {
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        ]);
        setModelsLoaded(true);
        setStatus('Posicione seu rosto na câmera...');
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Erro ao carregar modelos: ${message}`);
      }
    })();
    return () => { if (intervalRef.current) clearInterval(intervalRef.current); };
  }, []);

  // 2. Iniciar webcam quando modelos estiverem prontos
  useEffect(() => {
    if (!modelsLoaded) return;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        if (videoRef.current) videoRef.current.srcObject = stream;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setStatus(`Erro ao acessar câmera: ${message}`);
      }
    })();
  }, [modelsLoaded]);

  // Narra apenas a validação de maior prioridade que falhou
  function handleSpeak(): void {
    const message = allValid || failKey === null
      ? 'Todas as validações foram aprovadas!'
      : AUDIO_MESSAGES[failKey];

    speak(message);
    setIsSpeaking(true);
    const words = message.split(' ').length;
    setTimeout(() => setIsSpeaking(false), Math.max(2000, words * 400));
  }

  // 3. Loop de detecção ao iniciar o vídeo
  function handleVideoPlay(): void {
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const displaySize = { width: video.videoWidth, height: video.videoHeight };
    faceapi.matchDimensions(canvas, displaySize);

    intervalRef.current = setInterval(async () => {
      const detections = await faceapi
        .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
        .withFaceLandmarks();

      const ctx = canvas.getContext('2d') as CanvasRenderingContext2D;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (!detections.length) {
        setValidations(INITIAL_VALIDATIONS);
        setAllValid(false);
        setStatus('Nenhum rosto detectado.');
        return;
      }

      const detection = detections[0];
      const { box }   = detection.detection;
      const landmarks = detection.landmarks;

      const resized = faceapi.resizeResults([detection], displaySize);
      faceapi.draw.drawDetections(canvas, resized);
      faceapi.draw.drawFaceLandmarks(canvas, resized);

      const next: Validations = {
        faceDetected:    true,
        faceClose:       checkFaceClose(box, video.videoWidth),
        faceCentered:    checkFaceCentered(box, video.videoWidth, video.videoHeight),
        lookingStraight: checkLookingStraight(landmarks),
      };

      const valid = (Object.values(next) as boolean[]).every(Boolean);
      setValidations(next);
      setAllValid(valid);
      setStatus(valid ? 'Pronto!' : '');
    }, 200);
  }

  // Cor da borda: verde = tudo ok, vermelho = falhou, cinza = carregando
  const borderColor = !modelsLoaded
    ? '#9ca3af'
    : allValid
    ? '#059669'
    : '#dc2626';

  return (
    <div
      style={{
        display:        'flex',
        flexDirection:  'column',
        alignItems:     'center',
        width:          '100%',
        maxWidth:       480,
        margin:         '0 auto',
        padding:        16,
        fontFamily:     "'Segoe UI', sans-serif",
        boxSizing:      'border-box' as const,
      }}
    >
      {/* Título */}
      <h2 style={{ margin: '0 0 12px', fontSize: 20, color: '#111827', alignSelf: 'flex-start' }}>
        Reconhecimento facial
      </h2>

      {/* Container da câmera */}
      <div
        style={{
          position:     'relative',
          width:        '100%',
          borderRadius: 20,
          overflow:     'hidden',
          border:       `3px solid ${borderColor}`,
          transition:   'border-color 0.4s',
          background:   '#000',
          aspectRatio:  '4/3',
        }}
      >
        {/* Vídeo */}
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          onPlay={handleVideoPlay}
          style={{
            width:      '100%',
            height:     '100%',
            objectFit:  'cover',
            display:    'block',
          }}
        />

        {/* Canvas de landmarks */}
        <canvas
          ref={canvasRef}
          style={{
            position: 'absolute',
            inset:    0,
            width:    '100%',
            height:   '100%',
          }}
        />

        {/* ── Overlay superior: badge de prioridade + botão de áudio ── */}
        <div
          style={{
            position:       'absolute',
            top:            12,
            left:           12,
            right:          12,
            display:        'flex',
            alignItems:     'center',
            justifyContent: 'space-between',
            gap:            8,
          }}
        >
          <PriorityBadge failKey={failKey} allValid={allValid} />
          <AudioButton onClick={handleSpeak} isSpeaking={isSpeaking} />
        </div>

        {/* Mensagem de status (carregando / erro) */}
        {!modelsLoaded && (
          <div
            style={{
              position:       'absolute',
              inset:          0,
              display:        'flex',
              alignItems:     'center',
              justifyContent: 'center',
              backgroundColor:'rgba(0,0,0,0.55)',
              color:          '#fff',
              fontSize:       15,
              fontWeight:     500,
              padding:        16,
              textAlign:      'center',
            }}
          >
            {status}
          </div>
        )}
      </div>

      {/* ── Botão de captura (abaixo da câmera) ── */}
      <button
        disabled={!allValid}
        onClick={() => alert('Foto capturada! Implemente sua lógica aqui.')}
        style={{
          marginTop:       16,
          width:           '100%',
          padding:         '14px 0',
          backgroundColor: allValid ? '#059669' : '#d1d5db',
          color:           allValid ? '#fff'    : '#9ca3af',
          border:          'none',
          borderRadius:    12,
          fontSize:        16,
          fontWeight:      700,
          cursor:          allValid ? 'pointer' : 'not-allowed',
          transition:      'background-color 0.3s, color 0.3s',
        }}
      >
        {allValid ? 'Salvar e confirmar presença' : 'Aguardando validações...'}
      </button>
    </div>
  );
}