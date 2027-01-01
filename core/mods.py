MOD_BITS = {"ez": 2, "hd": 8, "ht": 256, "dt": 64, "hr": 16, "fl": 1024}
CONFLICTS = ({"ez", "hr"}, {"ht", "dt"})


def _combine_mods() -> dict[str, int]:
    combos: list[tuple[str, ...]] = [()]
    for mod in MOD_BITS:
        combos += [(*combo, mod) for combo in combos]
    return {
        "".join(combo) or "nm": sum(MOD_BITS[mod] for mod in combo)
        for combo in combos
        if not any(conflict <= set(combo) for conflict in CONFLICTS)
    }


MOD_COMBOS = _combine_mods()
