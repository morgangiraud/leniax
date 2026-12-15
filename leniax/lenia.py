import copy
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import jax

from . import utils as leniax_utils


@dataclass
class LeniaIndividual:
    """Decode one normalized proposal into a simulator configuration."""

    qd_config: Dict
    rng_key: jax.Array | None
    params: list = field(default_factory=list)

    def get_config(self) -> Dict:
        config = copy.deepcopy(self.qd_config)
        genotype = config.get('genotype', [])
        if len(genotype) != len(self.params):
            raise ValueError('Expected one parameter for every gene')
        raw = [round(v, 8) for v in self.params]
        updates = get_update_config(genotype, raw)
        for gene in genotype:
            key = gene['key']
            leniax_utils.get_param(config, key)
            leniax_utils.set_param(config, key, leniax_utils.get_param(updates, key))
        return config


def get_update_config(genotype: list, raw_values: List) -> Dict:
    """Return the configuration fields encoded by the normalized genes."""
    to_update: Dict = {}
    for gene, raw_val in zip(genotype, raw_values, strict=True):
        key_str = gene['key']
        domain = gene['domain']
        val_type = gene['type']
        if val_type == 'float':
            val = float(linear_scale(raw_val, domain))
        elif val_type == 'int':
            d = (domain[0], domain[1] + 1)
            val = min(domain[1], domain[0] + int(raw_val * (d[1] - d[0])))
        elif val_type == 'choice':
            val = domain[min(len(domain) - 1, int(raw_val * len(domain)))]
        else:
            raise ValueError(f"type {val_type} unknown")
        leniax_utils.set_param(to_update, key_str, val)

    return to_update


def linear_scale(raw_value: float, domain: Tuple[float, float]) -> float:
    """Scale linearly raw_value in domain

    Args:
        raw_value: a value in ``[0, 1]``
        domain: Domain bounding the final value

    Returns:
        The scaled value
    """
    val = domain[0] + (domain[1] - domain[0]) * raw_value

    return val


def log_scale(raw_value: float, domain: Tuple[float, float]) -> float:
    """Scale logarithmically raw_value in domain

    Args:
        raw_value: a value in ``[0, 1]``
        domain: Domain bounding the final value

    Returns:
        The scaled value
    """

    val = domain[0] * (domain[1] / domain[0])**raw_value

    return val
