import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { GithubLogo, MagnifyingGlass, SignIn, SignOut, WarningCircle } from '@phosphor-icons/react'
import { keepPreviousData, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useSearch } from '@tanstack/react-router'
import { useAudioPreview } from '../audio/AudioPreview'
import { fetchDefaultRecommendations, fetchMyGroups, fetchSession, logout, RateLimitError, recommendBeatmaps, retryWhenRateLimited, UnavailableBeatmapError } from '../../shared/api'
import { parseBeatmapIds } from '../../shared/beatmapIds'
import { modes, modeLabels } from '../../shared/types'
import type { BeatmapMetadata } from '../../shared/types'
import { avatarUrl, loginUrl, repositoryUrl, userUrl } from '../../shared/urls'
import { SourcePager } from './BeatmapCard'
import { buildRecommendRequest, clearFilters, defaultSearch, differOnlyInMods, firstPageSize, hasModdedFilter, maxResults, modCombos, nextPageSize, requestedMods, selectedMods } from './filters'
import type { RecommendSearch } from './filters'
import { PlayGroupTabs } from './PlayGroupTabs'
import { RecommendForm } from './RecommendForm'
import { LoadingResults, LoadingSource, LoadMore, ResultsList } from './ResultsList'
import styles from './RecommendPage.module.css'

const staleTime = 5 * 60_000
const randomSeed = () => Math.floor(Math.random() * 2 ** 31)
const pageSize = (offset: number) => offset === 0 ? firstPageSize : nextPageSize

function scrollToTop() {
  window.requestAnimationFrame(() => window.scrollTo({ top: 0, behavior: 'smooth' }))
}

export function RecommendPage() {
  const search = useSearch({ from: '/recommendations' })
  const navigate = useNavigate({ from: '/recommendations' })
  const queryClient = useQueryClient()
  const [selectedSourceId, setSelectedSourceId] = useState<number | null>(null)
  const [clickedSource, setClickedSource] = useState<BeatmapMetadata | null>(null)
  const [seed, setSeed] = useState(randomSeed)

  const session = useQuery({ queryKey: ['session'], queryFn: fetchSession, staleTime: Infinity })
  const groups = useQuery({
    queryKey: ['groups', search.mode],
    queryFn: ({ signal }) => fetchMyGroups(search.mode, signal),
    enabled: Boolean(session.data),
    staleTime,
    ...retryWhenRateLimited,
  })
  const playSources = new Map(groups.data?.sources.map((beatmap) => [beatmap.beatmap_id, beatmap]))
  const playGroups = (groups.data?.groups ?? []).map(({ label, mods, beatmap_ids: ids }) => ({
    label,
    mods: modCombos.find((combo) => combo === mods),
    beatmaps: ids.map((id) => playSources.get(id)!),
  }))
  const headerPending = session.isPending || (Boolean(session.data) && groups.isPending)

  const searchedIds = parseBeatmapIds(search.beatmap)
  const isBrowsing = searchedIds === null
  const group = search.group === 'random' ? undefined : playGroups.at(Math.min(search.group, playGroups.length - 1))
  const groupMods = isBrowsing ? group?.mods : undefined
  const mods = selectedMods(search, groupMods)
  const beatmapIds = searchedIds ?? group?.beatmaps.map((beatmap) => beatmap.beatmap_id) ?? null
  const awaitingGroups = search.group !== 'random' && headerPending

  const request = buildRecommendRequest(search, beatmapIds ?? [], groupMods)
  const recommend = useInfiniteQuery({
    queryKey: ['recommendations', request],
    queryFn: async ({ pageParam: offset, signal }) => ({ request, ...await recommendBeatmaps({ ...request, offset, top_k: pageSize(offset) }, signal) }),
    initialPageParam: 0,
    getNextPageParam: ({ results }, _pages, offset) => {
      const next = offset + pageSize(offset)
      return results.length === pageSize(offset) && next + nextPageSize <= maxResults ? next : undefined
    },
    enabled: beatmapIds !== null,
    placeholderData: keepPreviousData,
    staleTime,
    refetchOnReconnect: false,
    ...retryWhenRateLimited,
  })
  const defaultMods = requestedMods(search)
  const defaults = useQuery({
    queryKey: ['recommendations', 'default', search.mode, seed, defaultMods] as const,
    queryFn: ({ signal }) => fetchDefaultRecommendations(search.mode, defaultMods, seed, signal),
    enabled: beatmapIds === null && !awaitingGroups,
    placeholderData: (previous, query) => query?.queryKey[2] === search.mode && query.queryKey[3] === seed ? previous : undefined,
    staleTime,
  })

  const active = beatmapIds === null ? defaults : recommend
  const firstPage = beatmapIds === null ? undefined : recommend.data?.pages[0]
  const results = beatmapIds === null ? defaults.data?.results : recommend.data?.pages.flatMap((page) => page.results)
  const isAddingMods = active.isPlaceholderData
    && (firstPage === undefined || (differOnlyInMods(firstPage.request, request) && !hasModdedFilter(search)))
  const isLoading = active.isPlaceholderData ? !isAddingMods : active.isFetching && !recommend.isFetchingNextPage
  const error = recommend.isFetchNextPageError ? null : active.error
  const showLoading = isLoading || (!error && !results)
  const isRateLimited = active.failureReason instanceof RateLimitError
  const unavailableId = error instanceof UnavailableBeatmapError ? error.beatmapId : null

  const loadedSources = isBrowsing ? [] : firstPage?.sources.map((source) => source.metadata) ?? []
  const isSourceLoaded = loadedSources.map((source) => source.beatmap_id).join() === searchedIds?.join()
  const isSourceClicked = clickedSource !== null && String(clickedSource.beatmap_id) === searchedIds?.join()
  const sources = isSourceLoaded ? loadedSources : isSourceClicked ? [clickedSource] : []
  const selectedSource = sources.find((source) => source.beatmap_id === selectedSourceId) ?? sources.at(0)
  const loadedMode = recommend.isPlaceholderData ? undefined : loadedSources.at(0)?.mode

  const browsesForPp = isBrowsing && (group !== undefined || awaitingGroups || search.mods !== undefined)
  const matchByDefault = search.minPp === undefined && search.maxPp === undefined && !browsesForPp
  const showMatch = search.match ?? matchByDefault

  useEffect(() => {
    if (loadedMode && loadedMode !== search.mode) {
      void navigate({ search: (current) => ({ ...current, mode: loadedMode }), replace: true })
    }
  }, [loadedMode, search.mode, navigate])

  function show(values: RecommendSearch, replace = false) {
    void navigate({ search: { ...values, beatmap: parseBeatmapIds(values.beatmap)?.join(',') ?? '' }, replace })
  }

  function adjustView(values: Partial<RecommendSearch>) {
    void navigate({ search: { ...search, ...values }, replace: true, resetScroll: false })
  }

  function selectGroup(selected: RecommendSearch['group']) {
    if (selected === 'random' && search.group === 'random') {
      setSeed(randomSeed)
    } else {
      show({ ...search, group: selected, mods: undefined }, true)
    }
  }

  function searchBeatmap(beatmap: BeatmapMetadata, values: Partial<RecommendSearch> = { mods: search.mods ?? groupMods }) {
    if (beatmap.title) {
      queryClient.setQueryData<string | null>(['beatmap-title', search.mode, beatmap.beatmap_id], (title) => title ?? beatmap.title)
    }
    setClickedSource(beatmap)
    setSelectedSourceId(null)
    scrollToTop()
    show({ ...search, ...values, beatmap: String(beatmap.beatmap_id) })
  }

  async function signOut() {
    await logout()
    queryClient.setQueryData(['session'], null)
    queryClient.removeQueries({ queryKey: ['groups'] })
  }

  const audio = useAudioPreview((beatmap) => searchBeatmap(beatmap))
  const cardProps = { mods, playingSetId: audio.playingSetId, onPlayPreview: audio.playPreview }

  return (
    <main className={styles['app-shell']}>
      {selectedSource ? (
        <SourcePager beatmaps={sources} selected={selectedSource} onSelect={setSelectedSourceId} {...cardProps} />
      ) : !isBrowsing ? (
        isLoading ? <LoadingSource /> : null
      ) : (
        <header className={styles['header']}>
          {playGroups.length > 0 ? (
            <PlayGroupTabs
              groups={playGroups}
              selected={group ? playGroups.indexOf(group) : 'random'}
              onSelect={selectGroup}
              onSearch={(beatmap, index) => searchBeatmap(beatmap, { group: index, mods: playGroups[index] === group ? mods : playGroups[index].mods })}
            />
          ) : headerPending ? null : <Intro isLoggedIn={Boolean(session.data)} />}
        </header>
      )}

      <div className={styles['sticky-search']}>
        <RecommendForm
          key={search.mode}
          search={search}
          mods={mods}
          showMatch={showMatch}
          playedPp={groups.data?.ss_pp}
          sources={sources}
          unavailableId={unavailableId}
          onModsChange={(selected) => adjustView({ mods: selected })}
          onShowMatchChange={(match) => adjustView({ match: match === matchByDefault ? undefined : match })}
          onFiltersChange={(values) => show(values, true)}
          onBeatmapsChange={show}
          onSubmit={(values) => {
            scrollToTop()
            show(values)
          }}
          actions={(
            <div className={styles['search-actions']}>
              <div className={styles['mode-controls']} role="group" aria-label="Game mode">
                {modes.map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={search.mode === mode}
                    onClick={() => show({ ...defaultSearch, mode, match: search.match, group: search.group === 'random' ? 'random' : 0 })}
                  >{modeLabels[mode]}</button>
                ))}
              </div>
              <div className={styles['account-controls']}>
                {session.data ? (
                  <>
                    <a href={userUrl(session.data.user_id)} target="_blank" rel="noreferrer" aria-label={session.data.username} title={session.data.username}>
                      <img className={styles['avatar']} src={avatarUrl(session.data.user_id)} alt="" />
                    </a>
                    <button type="button" onClick={() => { void signOut() }} aria-label="log out" title="log out"><SignOut /></button>
                  </>
                ) : session.data === null ? <a href={loginUrl()}><SignIn />log in</a> : null}
              </div>
            </div>
          )}
        />
      </div>

      <div className={styles['results']} aria-busy={showLoading}>
        {showLoading ? (
          <LoadingResults isRateLimited={isRateLimited} />
        ) : error ? (
          <Notice
            role="alert"
            icon={<WarningCircle aria-hidden="true" />}
            title={unavailableId === null ? 'Couldn’t load recommendations' : 'Beatmap unavailable'}
            text={unavailableId === null ? error.message : `Beatmap #${unavailableId} couldn’t be downloaded. Try another ID or link.`}
          >
            <button type="button" onClick={() => { void active.refetch() }}>Try again</button>
            {unavailableId === null
              ? <button type="button" onClick={() => show({ ...search, beatmap: '' })}>Clear search</button>
              : <button type="button" onClick={() => show({ ...search, beatmap: searchedIds?.filter((id) => id !== unavailableId).join() ?? '' })}>Remove map</button>}
          </Notice>
        ) : results?.length ? (
          <>
            <ResultsList beatmaps={results} showMatch={showMatch} onSearch={searchBeatmap} {...cardProps} />
            {beatmapIds === null ? null : recommend.isFetchNextPageError ? (
              <div className={styles['notice-actions']} role="alert">
                <button type="button" onClick={() => { void recommend.fetchNextPage() }}>Couldn’t load more. Try again</button>
              </div>
            ) : recommend.hasNextPage && !recommend.isPlaceholderData ? (
              <LoadMore key={results.length} isRateLimited={isRateLimited} onReach={() => { void recommend.fetchNextPage({ cancelRefetch: false }) }} />
            ) : null}
          </>
        ) : (
          <Notice role="status" icon={<MagnifyingGlass aria-hidden="true" />} title="No matching beatmaps" text="Try widening your filters or searching a different map.">
            <button type="button" onClick={() => show(clearFilters(search), true)}>Clear filters</button>
            <button type="button" onClick={() => show({ ...defaultSearch, mode: search.mode, group: search.group, match: search.match })}>Choose another map</button>
          </Notice>
        )}
      </div>

      {audio.player}
    </main>
  )
}

function Intro({ isLoggedIn }: { isLoggedIn: boolean }) {
  return (
    <>
      <div className={styles['intro']}>
        <span>to find similar maps:</span>
        <span className={styles['steps']}>
          <span><strong>paste</strong> a link/id anywhere</span>
          <span><strong>click <MagnifyingGlass aria-label="search similar" /></strong> on any map below</span>
          {isLoggedIn ? null : <span><a href={loginUrl()}>log in</a> to use your top plays</span>}
        </span>
        <span className={styles['outro']}>have fun!</span>
      </div>
      <nav className={styles['site-links']}>
        <Link to="/about">about</Link>
        <a href={repositoryUrl} target="_blank" rel="noreferrer" aria-label="github" title="github"><GithubLogo /></a>
      </nav>
    </>
  )
}

type NoticeProps = {
  role: 'alert' | 'status'
  icon: ReactNode
  title: string
  text: string
  children: ReactNode
}

function Notice({ role, icon, title, text, children }: NoticeProps) {
  return (
    <section className={styles['notice']} role={role}>
      {icon}
      <h2>{title}</h2>
      <p>{text}</p>
      <div className={styles['notice-actions']}>{children}</div>
    </section>
  )
}
