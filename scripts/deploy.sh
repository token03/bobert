#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$1"
stage=$2
version=$3
repo=$4
compose=(docker compose -f compose.yaml -f compose.prod.yaml)
catalogs=(beatmaps.parquet)
log_archive=backups/server.log.gz
exec 9>.deploy.lock
flock -n 9 || { echo 'Another deployment is running' >&2; exit 1; }
cutover=0
previous=$(readlink runs/current)
if [ -n "$version" ] && [ -e "runs/$version" ]; then
    echo "runs/$version already exists" >&2
    exit 1
fi
container=$("${compose[@]}" ps -q api)
test -n "$container"
image=$(docker inspect --format '{{.Image}}' "$container")
"${compose[@]}" config > "$stage/compose.yaml"
printf 'services:\n  api:\n    image: %s\n' "$image" > "$stage/image.yaml"
replace() {
    if [ "$1" -ef "$2" ]; then rm -- "$1"; else mv -f -- "$1" "$2"; fi
}
archive_logs() {
    mkdir -p -- "$(dirname -- "$log_archive")"
    touch -- "$log_archive"
    { zcat -f -- "$log_archive"; "${compose[@]}" logs --no-color --timestamps api; } | tail -c 100M | gzip > "$stage/server.log.gz"
    mv -f -- "$stage/server.log.gz" "$log_archive"
}
rollback() {
    for file in "${catalogs[@]}"; do
        replace "$stage/previous/$file" "data/$file" || return
    done
    ln -sfn -- "$previous" runs/.current && mv -Tf -- runs/.current runs/current || return
    docker compose --project-directory "$PWD" -f "$stage/compose.yaml" -f "$stage/image.yaml" up -d --no-deps --no-build --pull never --force-recreate --wait --wait-timeout 180 api
}
finish() {
    status=$?
    trap - EXIT
    if [ "$status" != 0 ] && [ "$cutover" = 1 ]; then
        "${compose[@]}" logs --tail 80 api >&2 || true
        if rollback; then
            echo 'Deployment failed; previous API restored' >&2
        else
            echo "Rollback failed; recovery files retained at $stage" >&2
            exit 1
        fi
    fi
    docker image prune -af || status=1
    docker builder prune -af --filter until=1h || status=1
    if [ "$status" = 0 ]; then
        rm -rf -- "$stage"
        echo "Deployed ${version:-code}"
    else
        echo "Deployment files retained at $stage" >&2
    fi
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
echo 'Updating code'
git pull --ff-only
echo 'Building images while the current containers stay online'
"${compose[@]}" build
mkdir -p "$stage/previous"
for file in "${catalogs[@]}"; do
    cp -al -- "data/$file" "$stage/previous/$file"
done
if [ -n "$version" ]; then
    echo "Fetching changes in $repo@$version"
    mkdir -p "$stage/release/data"
    cp -al -- "runs/$previous/." "$stage/release/"
    for file in "${catalogs[@]}"; do
        cp -al -- "data/$file" "$stage/release/data/$file"
    done
    "${compose[@]}" run --rm -T --no-deps --user 0 \
        -e HF_TOKEN="$(sed -n 's/^HF_TOKEN=//p' .env)" -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
        -v "$stage/release:/app/release" \
        api python -m server.release "$repo" "$version" /app/release
fi
echo 'Archiving logs'
archive_logs
echo 'Switching API'
cutover=1
if [ -n "$version" ]; then
    for file in "${catalogs[@]}"; do
        replace "$stage/release/data/$file" "data/$file"
    done
    rmdir -- "$stage/release/data"
    mv -- "$stage/release" "runs/$version"
    ln -sfn -- "$version" runs/.current
    mv -Tf -- runs/.current runs/current
fi
"${compose[@]}" up -d --no-build --pull never --force-recreate --remove-orphans --wait --wait-timeout 180 api
cutover=0
