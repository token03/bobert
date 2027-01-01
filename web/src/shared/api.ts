import createClient from 'openapi-fetch'
import type { components, paths } from './schema'
import type { Histogram, ModCombo, Mode, RecommendRequest } from './types'

const client = createClient<paths>()
type Schemas = components['schemas']

export class UnavailableBeatmapError extends Error {
  readonly beatmapId: number

  constructor(beatmapId: number) {
    super(`Beatmap ${beatmapId} is unavailable`)
    this.beatmapId = beatmapId
  }
}

export async function recommendBeatmaps(body: RecommendRequest, signal?: AbortSignal): Promise<Schemas['RecommendResponse']> {
  const { data, error, response } = await client.POST('/api/recommend', {
    body: { ...body, mode: undefined },
    signal,
  })
  const unavailable = String((error as { detail?: unknown } | undefined)?.detail ?? '').match(/^beatmap (\d+) is unavailable$/)
  if (response.status === 404 && unavailable) {
    throw new UnavailableBeatmapError(Number(unavailable[1]))
  }
  if (!data) {
    throw new Error(typeof (error as { detail?: unknown })?.detail === 'string' ? String((error as { detail?: unknown })?.detail) : `Request failed with ${response.status}`)
  }

  return data
}

export async function fetchDefaultRecommendations(mode: Mode, mods: ModCombo | undefined, seed: number, signal?: AbortSignal): Promise<Schemas['DefaultRecommendResponse']> {
  const { data, response } = await client.GET('/api/recommend', { signal, params: { query: { mode, mods, seed } } })
  if (!data) {
    throw new Error(`Request failed with ${response.status}`)
  }

  return data
}

export async function fetchHistograms(mode: Mode, mods: ModCombo): Promise<Record<string, Histogram>> {
  const { data, response } = await client.GET('/api/histograms/{mode}', { params: { path: { mode }, query: { mods } } })
  if (!data) {
    throw new Error(`Request failed with ${response.status}`)
  }

  return data
}

const SESSION_HINT_COOKIE = 'bobert_logged_in'

function hasSessionHint(): boolean {
  return document.cookie.split('; ').some((cookie) => cookie.startsWith(`${SESSION_HINT_COOKIE}=`))
}

export async function fetchSession(): Promise<Schemas['Session'] | null> {
  if (!hasSessionHint()) return null
  const { data, response } = await client.GET('/api/me')
  if (response.status === 401) {
    document.cookie = `${SESSION_HINT_COOKIE}=; Path=/; Max-Age=0; SameSite=Lax`
    return null
  }
  if (!data) throw new Error(`Request failed with ${response.status}`)
  return data
}

export async function fetchMyGroups(mode: Mode, signal?: AbortSignal): Promise<Schemas['GroupResponse']> {
  const { data, response } = await client.GET('/api/me/groups', { signal, params: { query: { mode } } })
  if (!data) {
    throw new Error(`Request failed with ${response.status}`)
  }

  return data
}

export async function logout(): Promise<void> {
  const { response } = await client.POST('/api/auth/logout')
  if (!response.ok) {
    throw new Error(`Request failed with ${response.status}`)
  }
}
