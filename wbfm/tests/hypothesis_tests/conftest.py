try:
    from hypothesis import settings, Phase
except ImportError:  # optional; the tests skip themselves
    settings = None

if settings is not None:
    #
    settings.register_profile("quick", max_examples=2,
                              phases=[Phase.explicit, Phase.reuse])

    #
    settings.register_profile("noshrink", max_examples=100, deadline=None,
                              phases=[Phase.explicit, Phase.reuse, Phase.generate, Phase.target])

    #
    settings.register_profile("long", max_examples=1000)

    # Every example reloads the test project (about a second): a short search unless --hypothesis-profile is given
    settings.register_profile("wbfm_default", max_examples=10, stateful_step_count=10, deadline=None)
    if getattr(settings, '_current_profile', 'default') == 'default':
        settings.load_profile("wbfm_default")
