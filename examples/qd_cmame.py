"""Legacy command name. This now runs MAP-Elites with the original YAML presets."""

if __package__:
    from .qd_map_elites import run
else:
    from qd_map_elites import run

if __name__ == '__main__':
    run()
