from rlgym.rocket_league.state_mutators import MutatorSequence
from rlgym_tools.rocket_league.state_mutators.config_mutator import ConfigMutator

from .define_cars_mutator import DefineCarsMutator
from .kickoff_mutator import KickoffMutator

pebble_state_mutator = MutatorSequence(
    DefineCarsMutator(team_size_weights={(11, 11): 1}),
    KickoffMutator(),
    ConfigMutator(boost_consumption=0.25),
)
