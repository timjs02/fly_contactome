def _timer(repeats=5, sort_by="cumulative", limit=20, bid=16333):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if sort_by not in ("cumulative", "time"):
        raise ValueError("sort_by must be 'cumulative' or 'time'")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    def select_stage():
        return bush_analysis.select_splines_in_neuron_bounds(
            body_id=bid,
            padding_nm=2000,
        )

    def project_stage(iter):
        return next(iter)

    def profile_once(stage, *args):
        profiler = cProfile.Profile()
        result = profiler.runcall(stage, *args)

        code = stage.__code__
        key = (code.co_filename, code.co_firstlineno, code.co_name)
        stats = pstats.Stats(profiler)
        if key not in stats.stats:
            raise RuntimeError(f"Could not find profiled timing for {stage.__name__}")

        # The stage wrapper is called once, so its cumulative time is the stage duration.
        duration = stats.stats[key][3]
        return result, duration, profiler

    selection_times = []
    projection_times = []
    selection_stats = None
    projection_stats = None
    sel_cols, selection_seconds, profiler = profile_once(select_stage)
    selection_times.append(selection_seconds)
    
    if selection_stats is None:
        selection_stats = pstats.Stats(profiler)
    else:
        selection_stats.add(profiler)
    
    if not sel_cols:
        raise RuntimeError("No splines were selected; cannot time projection")
    
    iter_ = iter(bush_analysis.iter_project_on_splines(bid, sel_cols))
    
    for run in range(repeats):
        
        (column_key, _projection), projection_seconds, profiler = profile_once(
            project_stage, iter_
        )
        projection_times.append(projection_seconds)
        if projection_stats is None:
            projection_stats = pstats.Stats(profiler)
        else:
            projection_stats.add(profiler)

        print(
            f"Run {run + 1}: selection={selection_seconds:.3f}s, "
            f"projection ({column_key})={projection_seconds:.3f}s"
        )

    selection_median = float(np.median(selection_times))
    projection_median = float(np.median(projection_times))

    print(f"\nSelection median: {selection_median:.3f}s")
    print(f"Projection median: {projection_median:.3f}s")

    # print(f"\nSelection profile, sorted by {sort_by}:")
    # selection_stats.sort_stats(sort_by).print_stats(limit)

    print(f"\nProjection profile, sorted by {sort_by}:")
    projection_stats.sort_stats(sort_by).print_stats(limit) if projection_stats else None

    return selection_median, projection_median


selection_median, projection_median = _timer(repeats=5)