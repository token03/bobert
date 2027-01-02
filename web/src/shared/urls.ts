export function previewUrl(beatmapsetId: number): string {
  return `https://b.ppy.sh/preview/${beatmapsetId}.mp3`
}

export function coverUrl(beatmapsetId: number): string {
  return `https://assets.ppy.sh/beatmaps/${beatmapsetId}/covers/list.jpg`
}

export function wideCoverUrl(beatmapsetId: number): string {
  return `https://assets.ppy.sh/beatmaps/${beatmapsetId}/covers/cover.jpg`
}

export function userUrl(userId: number): string {
  return `https://osu.ppy.sh/users/${userId}`
}

export function avatarUrl(userId: number): string {
  return `https://a.ppy.sh/${userId}`
}

export const repositoryUrl = 'https://github.com/token03/bobert'

export function loginUrl(): string {
  return `/api/auth/login?next=${encodeURIComponent(window.location.pathname + window.location.search)}`
}
