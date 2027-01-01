import styles from './Dither.module.css'

type Tone = (x: number, y: number, aspect: number) => number

const matrixSize = 8

function bayer(x: number, y: number, size: number): number {
  if (size === 1) return 0
  const half = size / 2
  const quadrant = [[0, 2], [3, 1]][Math.floor(y / half)][Math.floor(x / half)]
  return 4 * bayer(x % half, y % half, half) + quadrant
}

const thresholds = Array.from({ length: matrixSize }, (_, y) => (
  Array.from({ length: matrixSize }, (_, x) => (bayer(x, y, matrixSize) + 0.5) / matrixSize ** 2)
))

function drawDither(canvas: HTMLCanvasElement, tone: Tone, dotSize: number) {
  const cellSize = Math.max(1, Math.round(dotSize * devicePixelRatio)) / devicePixelRatio
  const { clientWidth, clientHeight } = canvas.parentElement!
  const columns = Math.ceil(clientWidth / cellSize)
  const rows = Math.ceil(clientHeight / cellSize)
  canvas.width = columns
  canvas.height = rows
  canvas.style.width = `${columns * cellSize}px`
  const context = canvas.getContext('2d')!
  context.fillStyle = getComputedStyle(canvas).color
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const x = (column + 0.5 - columns / 2) / rows
      const y = (row + 0.5) / rows - 0.5
      if (tone(x, y, columns / rows) > thresholds[row % matrixSize][column % matrixSize]) {
        context.fillRect(column, row, 1, 1)
      }
    }
  }
}

function Dither({ tone, dotSize = 2 }: { tone: Tone; dotSize?: number }) {
  return <canvas ref={(canvas) => { if (canvas) drawDither(canvas, tone, dotSize) }} className={styles['dither']} aria-hidden="true" />
}

const diagonalTone: Tone = (x, y, aspect) => 0.5 + (x / aspect + y) / 2

export function DiagonalDither() {
  return <Dither tone={diagonalTone} />
}

const ridges = [
  { base: -0.16, brightness: 0.5, falloff: 2 },
  { base: 0.06, brightness: 0.78, falloff: 2.6 },
  { base: 0.28, brightness: 1, falloff: 2.2 },
]

function seededRandom(seed: number, index: number) {
  const value = Math.sin(seed * 12.9898 + index * 78.233) * 43758.5453
  return value - Math.floor(value)
}

function dunesTone(seed: number): Tone {
  const dunes = ridges.map((ridge, index) => ({
    ...ridge,
    phase: seededRandom(seed, index * 3) * 2 * Math.PI,
    frequency: 3 + seededRandom(seed, index * 3 + 1) * 3,
    height: 0.05 + seededRandom(seed, index * 3 + 2) * 0.06,
  }))
  return (x, y) => {
    const sky = Math.max(0, 0.07 - y * 0.17)
    return dunes.reduce((behind, { base, brightness, falloff, phase, frequency, height }) => {
      const wave = Math.sin(x * frequency + phase) + 0.35 * Math.sin(2.1 * x * frequency + 2 * phase)
      const depth = y - base - wave * height
      return depth > 0 ? Math.max(0.02, brightness - depth * falloff) : behind
    }, sky)
  }
}

export function DunesDither({ seed }: { seed: number }) {
  return <Dither tone={dunesTone(seed)} />
}

type Slope = { previous: number; height: number; next: number }

function slopeTone({ previous, height, next }: Slope): Tone {
  return (x, y, aspect) => {
    const offset = x / aspect
    const neighbor = offset < 0 ? previous : next
    const blend = (1 - Math.cos(offset * Math.PI)) / 2
    const depth = height + (neighbor - height) * blend - (0.5 - y)
    return depth > 0 ? 1 - depth * 0.6 : 0
  }
}

export function SlopeDither({ previous, height, next }: Slope) {
  return <Dither tone={slopeTone({ previous, height, next })} dotSize={1} />
}
