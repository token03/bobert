import { useEffect, useRef, useState } from 'react'
import { Tabs } from '@base-ui/react/tabs'
import { GithubLogo, MagnifyingGlass, SignIn, SignOut, WarningCircle } from '@phosphor-icons/react'
import { infiniteQueryOptions, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useSearch } from '@tanstack/react-router'
import { AudioPreviewBar } from '../audio/AudioPreviewBar'
import { useAudioPreview } from '../audio/useAudioPreview'
import { fetchDefaultRecommendations, fetchMyGroups, fetchSession, logout, RateLimitError, recommendBeatmaps, retryWhenRateLimited, UnavailableBeatmapError } from '../../shared/api'
import { parseBeatmapIds } from '../../shared/beatmapIds'
import { copyText } from '../../shared/copy'
import type { BeatmapMetadata, ModCombo, RecommendRequest } from '../../shared/types'
import { avatarUrl, loginUrl, repositoryUrl, userUrl } from '../../shared/urls'
import { modes, modeLabels } from '../../shared/types'
import { buildRecommendRequest, clearFilters, defaultSearch, differOnlyInMods, modCombos, firstPageSize, maxResults, nextPageSize, requestedMods, selectedMods } from './filters'
import type { RecommendSearch } from './filters'
import { PlayGroupTabs } from './PlayGroupTabs'
import { RecommendForm } from './RecommendForm'
import { SourceBeatmapCard } from './BeatmapCard'
import { LoadingResultsList, LoadMore, ResultsList } from './ResultsList'
import cardStyles from './BeatmapCard.module.css'
import listStyles from './ResultsList.module.css'
import styles from './RecommendPage.module.css'

type HistoryMode = 'push' | 'replace'

const staleTime = 5 * 60_000
const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

function pageSize(offset: number) {
  return offset === 0 ? firstPageSize : nextPageSize
}

function recommendationPages(request: RecommendRequest) {
  return infiniteQueryOptions({
    queryKey: ['recommendations', request] as const,
    queryFn: async ({ pageParam: offset, signal }) => ({ request, ...await recommendBeatmaps({ ...request, offset, top_k: pageSize(offset) }, signal) }),
    initialPageParam: 0,
    getNextPageParam: ({ results }, _pages, offset) => {
      const next = offset + pageSize(offset)
      return results.length === pageSize(offset) && next + nextPageSize <= maxResults ? next : undefined
    },
    staleTime,
    ...retryWhenRateLimited,
    refetchOnReconnect: false,
  })
}

function recommendationOptions(search: RecommendSearch) {
  const beatmapIds = parseBeatmapIds(search.beatmap)
  return infiniteQueryOptions({
    ...recommendationPages(buildRecommendRequest(search, beatmapIds ?? [])),
    enabled: beatmapIds !== null,
    placeholderData: (previous) => previous?.pages[0].request.mode === search.mode ? previous : undefined,
  })
}

export function RecommendPage() {
  const search = useSearch({ from: '/recommendations' })
  const navigate = useNavigate({ from: '/recommendations' })
  const queryClient = useQueryClient()
  const resultsRef = useRef<HTMLDivElement>(null)
  const [outgoingResults, setOutgoingResults] = useState<BeatmapMetadata[] | null>(null)
  const [resultsHeight, setResultsHeight] = useState(0)
  const [selectedSourceId, setSelectedSourceId] = useState<number | null>(null)
  const [optimisticSource, setOptimisticSource] = useState<BeatmapMetadata | null>(null)
  const [seed, setSeed] = useState(randomSeed)
  const audio = useAudioPreview({ onError: console.error })
  const beatmapIds = parseBeatmapIds(search.beatmap)
  const recommend = useInfiniteQuery(recommendationOptions(search))
  const session = useQuery({ queryKey: ['session'], queryFn: fetchSession, staleTime: Infinity })
  const groups = useQuery({
    queryKey: ['groups', search.mode],
    queryFn: ({ signal }) => fetchMyGroups(search.mode, signal),
    enabled: Boolean(session.data),
    staleTime,
    ...retryWhenRateLimited,
  })
  const playSources = new Map(groups.data?.sources.map((beatmap) => [beatmap.beatmap_id, beatmap]))
  const playGroups = (groups.data?.groups ?? []).map(({ label, mods, beatmap_ids: ids }) => ({ label, mods, beatmaps: ids.map((id) => playSources.get(id)!) }))
  const group = search.group === 'random' ? undefined : playGroups.at(Math.min(search.group, playGroups.length - 1))
  const groupMods = beatmapIds === null ? modCombos.find((mods) => mods === group?.mods) : undefined
  const mods = selectedMods(search, groupMods)
  const groupIds = group?.beatmaps.map((beatmap) => beatmap.beatmap_id)
  const headerPending = session.isPending || (Boolean(session.data) && groups.isPending)
  const awaitingGroups = search.group !== 'random' && headerPending
  const hasPpFilter = search.minPp !== undefined || search.maxPp !== undefined
  const browsesForPp = beatmapIds === null && (group !== undefined || awaitingGroups || search.mods !== undefined)
  const matchByDefault = !hasPpFilter && !browsesForPp
  const showMatch = search.match ?? matchByDefault
  const groupRequest = buildRecommendRequest(search, groupIds ?? [], groupMods)
  const personal = useInfiniteQuery({
    ...recommendationPages(groupRequest),
    enabled: beatmapIds === null && group !== undefined,
    placeholderData: (previous, query) => query && differOnlyInMods(query.queryKey[1], groupRequest) ? previous : undefined,
  })
  const defaultMods = requestedMods(search)
  const defaults = useQuery({
    queryKey: ['recommendations', 'default', search.mode, seed, defaultMods] as const,
    queryFn: ({ signal }) => fetchDefaultRecommendations(search.mode, defaultMods, seed, signal),
    enabled: beatmapIds === null && !awaitingGroups && group === undefined,
    staleTime,
    placeholderData: (previous, query) => query?.queryKey[2] === search.mode && query.queryKey[3] === seed ? previous : undefined,
  })
  const browse = group ? personal : defaults
  const browseResults = group ? personal.data?.pages.flatMap(({ results }) => results) : defaults.data?.results
  const paged = beatmapIds !== null ? recommend : group ? personal : null
  const response = beatmapIds === null ? null : recommend.data?.pages[0] ?? null
  const sourcesMatch = beatmapIds !== null
    && response !== null
    && response.sources.length === beatmapIds.length
    && response.sources.every((source, index) => source.beatmap_id === beatmapIds[index])
  const sourceBeatmaps = sourcesMatch
    ? response.sources.map((source) => source.metadata)
    : beatmapIds?.length === 1 && optimisticSource?.beatmap_id === beatmapIds[0]
      ? [optimisticSource]
      : []
  const selectedSource = sourceBeatmaps.find((beatmap) => beatmap.beatmap_id === selectedSourceId) ?? sourceBeatmaps[0] ?? null
  const isAddingMods = beatmapIds === null
    ? browse.isPlaceholderData
    : recommend.isPlaceholderData && response !== null && differOnlyInMods(response.request, recommendationOptions(search).queryKey[1])
  const isLoading = (recommend.isFetching || browse.isFetching) && !isAddingMods && !paged?.isFetchingNextPage
  const requestError = paged?.isFetchNextPageError ? null : beatmapIds === null ? browse.error : recommend.error
  const isRateLimited = (beatmapIds === null ? browse : recommend).failureReason instanceof RateLimitError
  const unavailableBeatmapId = requestError instanceof UnavailableBeatmapError ? requestError.beatmapId : null

  useEffect(() => {
    const inferredMode = response?.sources[0]?.metadata.mode
    if (!response || recommend.isPlaceholderData || !inferredMode || inferredMode === search.mode) return
    const values = { ...search, mode: inferredMode }
    queryClient.setQueryData(recommendationOptions(values).queryKey, { pages: [response], pageParams: [0] })
    void navigate({ search: values, replace: true })
  }, [response, recommend.isPlaceholderData, search, queryClient, navigate])

  useEffect(() => {
    if (requestError) {
      console.error(requestError)
    }
  }, [requestError])

  function scrollToPageTop() {
    window.requestAnimationFrame(() => {
      window.scrollTo({ top: 0, behavior: 'smooth' })
    })
  }

  function exitResults() {
    if (hasResults && !isLoading) {
      setResultsHeight(resultsRef.current?.getBoundingClientRect().height ?? 0)
      setOutgoingResults(resultBeatmaps)
    }
  }

  async function runRecommend(values: RecommendSearch, historyMode: HistoryMode = 'push', shouldScroll = true) {
    exitResults()

    const normalizedValues = {
      ...values,
      beatmap: parseBeatmapIds(values.beatmap)?.join(',') ?? '',
    }
    const options = recommendationOptions(normalizedValues)

    await queryClient.invalidateQueries({ queryKey: options.queryKey, exact: true, refetchType: 'none' })
    await navigate({ search: normalizedValues, replace: historyMode === 'replace' })

    try {
      const data = await queryClient.fetchInfiniteQuery({ ...options, pages: 1 })
      if (shouldScroll) {
        scrollToPageTop()
      }
      return data
    } catch {
      return null
    }
  }

  function runAutoRecommend(values: RecommendSearch) {
    if (!parseBeatmapIds(values.beatmap)) {
      void navigate({ search: values, replace: true })
      return
    }

    void runRecommend(values, 'replace', false)
  }

  async function resetRecommendations(values: RecommendSearch) {
    if (parseBeatmapIds(values.beatmap)) {
      await runRecommend(values, 'replace', false)
      return
    }

    await navigate({ search: clearFilters(values), replace: true })
  }

  function selectGroup(selected: RecommendSearch['group']) {
    exitResults()
    if (selected === 'random' && search.group === 'random') {
      setSeed(randomSeed)
      return
    }
    void navigate({ search: { ...search, group: selected, mods: undefined }, replace: true })
  }

  function selectMods(selected: ModCombo) {
    void navigate({
      search: { ...search, mods: selected },
      replace: true,
      resetScroll: false,
    })
  }

  function toggleMatch(match: boolean) {
    void navigate({ search: { ...search, match: match === matchByDefault ? undefined : match }, replace: true, resetScroll: false })
  }

  async function signOut() {
    await logout()
    queryClient.setQueryData(['session'], null)
    queryClient.removeQueries({ queryKey: ['groups'] })
  }

  async function updateBeatmaps(values: RecommendSearch) {
    if (!parseBeatmapIds(values.beatmap)) {
      exitResults()
      await navigate({ search: values })
      return
    }
    await runRecommend(values, 'push', false)
  }

  async function searchBeatmap(beatmap: BeatmapMetadata, values: RecommendSearch = { ...search, mods: search.mods ?? groupMods }) {
    if (beatmap.title) {
      queryClient.setQueryData<string | null>(['beatmap-title', search.mode, beatmap.beatmap_id], (title) => title ?? beatmap.title)
    }
    setOptimisticSource(beatmap)
    setSelectedSourceId(null)
    scrollToPageTop()
    await runRecommend({ ...values, beatmap: String(beatmap.beatmap_id) }, 'push', false)
  }

  function searchGroupBeatmap(beatmap: BeatmapMetadata, index: number) {
    const groupCombo = modCombos.find((combo) => combo === playGroups[index].mods)
    void searchBeatmap(beatmap, { ...search, group: index, mods: playGroups[index] === group ? mods : groupCombo })
  }

  const defaultResults = beatmapIds === null ? browseResults : undefined
  const searchResults = response && recommend.data?.pages.flatMap(({ results }) => results)
  const resultBeatmaps = searchResults ?? defaultResults ?? []
  const hasResults = resultBeatmaps.length > 0
  const showDefaultResults = defaultResults !== undefined
  const showLoadingRecommendations = isLoading || (!requestError && !response && !showDefaultResults)
  const searchActions = (
    <div className={styles['search-actions']}>
      <div className={styles['mode-controls']} role="group" aria-label="Game mode">
        {modes.map((mode) => (
          <button
            key={mode}
            type="button"
            aria-pressed={search.mode === mode}
            onClick={() => {
              setOutgoingResults(null)
              void navigate({ search: { ...defaultSearch, mode, match: search.match, group: search.group === 'random' ? 'random' : 0 } })
            }}
          >{modeLabels[mode]}</button>
        ))}
      </div>
      <div className={styles['account-controls']}>
        {session.data ? (
          <>
            <a href={userUrl(session.data.user_id)} target="_blank" rel="noreferrer" aria-label={session.data.username} title={session.data.username}>
              <img className={styles['avatar']} src={avatarUrl(session.data.user_id)} alt="" />
            </a>
            <button type="button" onClick={() => { void signOut() }} aria-label="log out" title="log out">
              <SignOut />
            </button>
          </>
        ) : session.data === null ? (
          <a href={loginUrl()}>
            <SignIn />
            log in
          </a>
        ) : null}
      </div>
    </div>
  )
  const recommendForm = (
    <div className={styles['sticky-search-wrap']}>
      <RecommendForm
        key={search.mode}
        search={search}
        mods={mods}
        showMatch={showMatch}
        playedPp={groups.data?.ss_pp}
        sources={sourceBeatmaps}
        unavailableBeatmapId={unavailableBeatmapId}
        actions={searchActions}
        onModsChange={selectMods}
        onShowMatchChange={toggleMatch}
        onFiltersChange={runAutoRecommend}
        onBeatmapsChange={(values) => {
          void updateBeatmaps(values)
        }}
        onSubmit={(values) => {
          void runRecommend(values)
        }}
        onReset={(values) => {
          void resetRecommendations(values)
        }}
      />
    </div>
  )

  async function copyBeatmapId(beatmapId: number) {
    await copyText(String(beatmapId))
  }

  const resultsList = (beatmaps: BeatmapMetadata[]) => (
    <ResultsList
      beatmaps={beatmaps}
      mods={mods}
      showMatch={showMatch}
      onCopy={copyBeatmapId}
      onSearch={searchBeatmap}
      isLoading={isLoading}
      onPlayPreview={(beatmap: BeatmapMetadata) => audio.playPreview(beatmap)}
      activePreviewSetId={audio.activeBeatmap?.beatmapset_id ?? null}
      isPreviewPlaying={audio.isPlaying}
    />
  )
  const showSourcePlaceholder = !selectedSource && isLoading && beatmapIds !== null

  return (
    <main className={styles['app-shell']}>
      {audio.audioElement}

      <section className={styles['results-panel']}>
        <div className={styles['recommend-layout']}>
          {selectedSource ? (
            <SourceBeatmapPager
              beatmaps={sourceBeatmaps}
              beatmap={selectedSource}
              mods={mods}
              onSelect={setSelectedSourceId}
              onCopy={copyBeatmapId}
              onPlayPreview={(beatmap) => audio.playPreview(beatmap)}
              activePreviewSetId={audio.activeBeatmap?.beatmapset_id ?? null}
              isPreviewPlaying={audio.isPlaying}
            />
          ) : showSourcePlaceholder ? (
            <div className={`${cardStyles['beatmap-card']} ${cardStyles['source-card']} ${styles['source-card-placeholder']}`} data-card-variant="source" aria-hidden="true">
              <div className={`${cardStyles['cover-preview']} ${cardStyles['source-cover']} ${listStyles['loading-result-cover']}`} />
              <div className={`${cardStyles['beatmap-card-content']} ${cardStyles['source-content']}`}>
                <div className={`${cardStyles['source-copy']} ${listStyles['loading-result-copy']}`}>
                  <span className={`${listStyles['loading-result-line']} ${listStyles['loading-result-title']}`} />
                  <span className={`${listStyles['loading-result-line']} ${listStyles['loading-result-artist']}`} />
                  <span className={`${listStyles['loading-result-line']} ${listStyles['loading-result-version']}`} />
                </div>
                <div className={`${cardStyles['source-meta']} ${listStyles['loading-result-meta']}`}>
                  <span className={`${listStyles['loading-result-line']} ${listStyles['loading-result-creator']}`} />
                </div>
                <div className={cardStyles['stat-strip']}>
                  <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-main']}`}>
                    {Array.from({ length: 3 }, (_, stat) => (
                      <div key={stat} className={cardStyles['stat-item']}>
                        <span className={`${listStyles['loading-result-stat']} ${listStyles['loading-result-stat-icon']}`} />
                        <span className={`${listStyles['loading-result-stat']} ${listStyles['loading-result-stat-main']}`} />
                      </div>
                    ))}
                  </div>
                  <div className={cardStyles['stat-side']}>
                    <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-sub']}`}>
                      {Array.from({ length: 4 }, (_, stat) => (
                        <div key={stat} className={cardStyles['stat-item']}>
                          <span className={`${listStyles['loading-result-stat']} ${listStyles['loading-result-stat-label']}`} />
                          <span className={`${listStyles['loading-result-stat']} ${listStyles['loading-result-stat-main']}`} />
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : beatmapIds === null ? (
            <header className={styles['header']}>
              {playGroups.length > 0 ? (
                <PlayGroupTabs groups={playGroups} selected={group ? playGroups.indexOf(group) : 'random'} onSelect={selectGroup} onSearch={searchGroupBeatmap} />
              ) : headerPending ? null : (
                <>
                  <div className={styles['intro']}>
                    <span>to find similar maps:</span>
                    <span className={styles['steps']}>
                      <span><strong>paste</strong> a link/id anywhere</span>
                      <span><strong>click <MagnifyingGlass aria-label="search similar" /></strong> on any map below</span>
                      {session.data ? null : <span><a href={loginUrl()}>log in</a> to use your top plays</span>}
                    </span>
                    <span className={styles['outro']}>have fun!</span>
                  </div>
                  <nav className={styles['site-links']}>
                    <Link to="/about">about</Link>
                    <a href={repositoryUrl} target="_blank" rel="noreferrer" aria-label="github" title="github"><GithubLogo /></a>
                  </nav>
                </>
              )}
            </header>
          ) : null}
          {recommendForm}
          <div
            ref={resultsRef}
            className={`${styles['result-list-wrap']}${outgoingResults ? ` ${styles['results-exiting']}` : ''}`}
            aria-busy={showLoadingRecommendations || outgoingResults !== null}
            inert={outgoingResults !== null}
            style={outgoingResults || showLoadingRecommendations ? { minHeight: resultsHeight } : undefined}
            onAnimationEnd={(event) => {
              if (event.target === event.currentTarget && outgoingResults) {
                setOutgoingResults(null)
              }
            }}
          >
            {outgoingResults ? (
              resultsList(outgoingResults)
            ) : showLoadingRecommendations ? (
              <LoadingResultsList isRateLimited={isRateLimited} />
            ) : requestError ? (
              <section className={styles['empty-results']} role="alert">
                <WarningCircle aria-hidden="true" />
                <h2>{unavailableBeatmapId === null ? 'Couldn’t load recommendations' : 'Beatmap unavailable'}</h2>
                <p>{unavailableBeatmapId === null ? requestError.message : `Beatmap #${unavailableBeatmapId} couldn’t be downloaded. Try another ID or link.`}</p>
                <div className={styles['state-actions']}>
                  <button type="button" onClick={() => { void (beatmapIds === null ? browse.refetch() : recommend.refetch()) }}>Try again</button>
                  <button type="button" onClick={() => { void updateBeatmaps({ ...search, beatmap: unavailableBeatmapId === null ? '' : (beatmapIds ?? []).filter((id) => id !== unavailableBeatmapId).join(',') }) }}>{unavailableBeatmapId === null ? 'Clear search' : 'Remove map'}</button>
                </div>
              </section>
            ) : hasResults ? (
              <>
                {resultsList(resultBeatmaps)}
                {paged?.isFetchNextPageError ? (
                  <div className={styles['state-actions']} role="alert">
                    <button type="button" onClick={() => { void paged.fetchNextPage() }}>Couldn’t load more. Try again</button>
                  </div>
                ) : paged?.hasNextPage && !paged.isPlaceholderData ? (
                  <LoadMore key={resultBeatmaps.length} isRateLimited={isRateLimited} onReach={() => { void paged.fetchNextPage({ cancelRefetch: false }) }} />
                ) : null}
              </>
            ) : (response !== null || showDefaultResults) ? (
              <section className={styles['empty-results']} role="status">
                <MagnifyingGlass aria-hidden="true" />
                <h2>No matching beatmaps</h2>
                <p>Try widening your filters or searching a different map.</p>
                <div className={styles['state-actions']}>
                  <button type="button" onClick={() => { void resetRecommendations(clearFilters(search)) }}>Clear filters</button>
                  <button type="button" onClick={() => { void updateBeatmaps({ ...defaultSearch, mode: search.mode, group: search.group, match: search.match }) }}>Choose another map</button>
                </div>
              </section>
            ) : null}
          </div>
        </div>
      </section>

      {audio.activeBeatmap ? (
        <AudioPreviewBar
          beatmap={audio.activeBeatmap}
          audioRef={audio.audioRef}
          visible={audio.visible}
          isPlaying={audio.isPlaying}
          duration={audio.duration}
          volume={audio.volume}
          muted={audio.muted}
          onSearch={searchBeatmap}
          onTogglePlay={audio.toggleActive}
          onSeek={audio.seek}
          onToggleMuted={audio.toggleMuted}
          onVolumeChange={audio.changeVolume}
          onPointerDown={audio.showTemporarily}
        />
      ) : null}
    </main>
  )
}

type SourceBeatmapPagerProps = {
  beatmaps: BeatmapMetadata[]
  beatmap: BeatmapMetadata
  mods: ModCombo
  onSelect: (beatmapId: number) => void
  onCopy: (beatmapId: number) => Promise<void>
  onPlayPreview: (beatmap: BeatmapMetadata) => Promise<void>
  activePreviewSetId: number | null
  isPreviewPlaying: boolean
}

function SourceBeatmapPager({ beatmaps, beatmap, mods, onSelect, onCopy, onPlayPreview, activePreviewSetId, isPreviewPlaying }: SourceBeatmapPagerProps) {
  const card = (
    <SourceBeatmapCard
      key={beatmap.beatmap_id}
      beatmap={beatmap}
      mods={mods}
      onCopy={onCopy}
      onPlayPreview={onPlayPreview}
      activePreviewSetId={activePreviewSetId}
      isPreviewPlaying={isPreviewPlaying}
    />
  )

  if (beatmaps.length < 2) {
    return card
  }

  return (
    <Tabs.Root className={styles['source-pager']} value={beatmap.beatmap_id} onValueChange={(beatmapId) => onSelect(beatmapId as number)}>
      <Tabs.Panel className={styles['source-panel']} value={beatmap.beatmap_id}>{card}</Tabs.Panel>
      <Tabs.List className={styles['source-tabs']} activateOnFocus aria-label="Source beatmaps">
        {beatmaps.map((source, index) => (
          <Tabs.Tab
            className={styles['source-tab']}
            key={source.beatmap_id}
            value={source.beatmap_id}
            aria-label={`Source ${index + 1} of ${beatmaps.length}: ${source.title ?? `Beatmap ${source.beatmap_id}`}`}
            title={source.title ?? `Beatmap ${source.beatmap_id}`}
          />
        ))}
      </Tabs.List>
    </Tabs.Root>
  )
}
