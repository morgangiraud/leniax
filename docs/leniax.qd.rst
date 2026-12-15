Organism discovery and evolutionary search
==========================================

.. currentmodule:: leniax.qd

.. automodule:: leniax.qd

Use :func:`leniax.organism_search.discover` for a fixed list of growth
parameters. Use :func:`run_qd_search` to evolve rules and archive the
organisms that survive independent replay.

.. autofunction:: leniax.organism_search.discover
.. autofunction:: run_qd_search
.. autofunction:: search_devices
.. autofunction:: build_optimizer
.. autofunction:: decode_rules
.. autofunction:: score_organisms
.. autofunction:: feedback

Optimizer feedback
------------------

Pass one list of discoveries per proposed rule to
:meth:`leniax.map_elites.GridSearch.tell`. Keep the order returned by
:meth:`leniax.map_elites.GridSearch.ask` and use an empty list for a
rule that produced no viable individuals.

.. autoclass:: leniax.map_elites.Discovery
.. autoclass:: leniax.map_elites.Feedback
.. autoclass:: leniax.map_elites.Elite
.. autoclass:: leniax.cma_me.CmaMe
.. autoclass:: leniax.map_elites.MapElites
.. autoclass:: leniax.map_elites.GridSearch
    :members: ask, tell
.. autoclass:: leniax.map_elites.GridArchive
    :members: coverage, get_index, add

Interactive galleries
---------------------

.. autofunction:: leniax.atlas.build_atlas
.. autofunction:: leniax.atlas.compare
