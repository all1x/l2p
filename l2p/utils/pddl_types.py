"""
PDDL Data Models (Pydantic)

All PDDL concepts are modeled as ``pydantic.BaseModel`` subclasses with strict
validation. These are the core data structures that flow through every L2P
pipeline — generation, validation, formatting, and planning.

Organization
------------
Each class has a ``tag`` class variable (XML tag tuple) used by the LLM
output parser to identify which XML block maps to which model:

Validation
----------
Many models carry ``field_validator`` decorators for early rejection of
invalid data at parse time (e.g., ``Parameter`` requires ``?`` prefix,
``Metric.optimization`` must be ``minimize``/``maximize``).
"""

from pydantic import BaseModel, Field, field_validator
from typing import Any, ClassVar, Dict, List, Optional, Union, Set

# ---------------------------------------------------------------------------
# PDDL DOMAIN CLASSES
# ---------------------------------------------------------------------------

"""
LogicalCondition represents a single logical node in a PDDL formula. This type 
alias allows the LLM to output a mix of simple strings and recursive dictionaries:

    1. Simple Predicates & Numeric Checks (str): 
        "(at ?r ?l)"
        "(>= (battery-level ?r) 20)"

    2. Basic Logical Operators (Dict): 
        # NOT
        {
            "operator": "not",
            "condition": "(busy ?r)"
        }
        
        # AND / OR (Can contain nested conditions)
        {
            "operator": "and",  # or "or"
            "conditions": [
                "(has-power ?r)",
                {"operator": "not", "condition": "(busy ?r)"}
            ]
        }
        
        # IMPLY (Requires antecedent and consequent)
        {
            "operator": "imply",
            "antecedent": ["(at ?r ?l)"],
            "consequent": ["(can-transmit ?r)"]
        }

    3. Quantifiers (Dict):
            # FORALL / EXISTS
            {
                "quantifier": "forall",  # or "exists"
                "parameters": [{"variable": "?p", "type": "packet"}],
                "conditions": [
                    "(transmitted ?p)"
                ]
            }
"""
LogicalCondition = Union[str, Dict[str, Any]]


class Requirement(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": ":typing",
        "desc": "Enables typed variables"
    }
    """

    tag: ClassVar[tuple] = ("requirements", "requirement")
    name: str
    desc: Optional[str] = None

    @field_validator("name")
    @classmethod
    def check_colon(cls, r: str) -> str:
        if not r.startswith(":"):
            raise ValueError(f"Requirement name '{r}' must start with ':'")
        return r

    @classmethod
    def _example(cls) -> dict:
        return {"name": ":strips", "desc": "Optional (str)"}


class PDDLType(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "rover",
        "parent": "vehicle",
        "desc": "A planetary rover"
    }
    """

    tag: ClassVar[tuple] = ("types", "type")
    name: str
    parent: str
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {"name": "vehicle", "parent": "object", "desc": "Optional (str)"}


class Constant(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "base_station",
        "type": "location",
        "desc": "The main hub"
    }
    """

    tag: ClassVar[tuple] = ("constants", "constant","CONSTANTS","CONSTANT")
    name: str
    type: str
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {"name": "base_station", "type": "waypoint", "desc": "Optional (str)"}


class Parameter(BaseModel):
    """
    Expected JSON format (example):
    {
        "variable": "?r",
        "type": "rover",
        "desc": "A rover"
    }
    """

    tag: ClassVar[tuple] = ("parameters", "parameter")
    variable: str
    type: str
    desc: Optional[str] = None

    @field_validator("variable")
    @classmethod
    def check_question_mark(cls, v: str) -> str:
        if not v.startswith("?"):
            raise ValueError(f"Parameter variable '{v}' must start with '?'")
        return v

    @classmethod
    def _example(cls) -> dict:
        return {"variable": "?r", "type": "rover", "desc": "Optional (str)"}


class Predicate(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "at",
        "params": [
            {"variable": "?r", "type": "rover"},
            {"variable": "?l", "type": "location"}
        ],
        "desc": "True if rover is at location"
    }
    """

    tag: ClassVar[tuple] = ("predicates", "predicate","PREDICATES","PREDICATE")
    name: str
    params: List[Parameter]
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "name": "at",
            "params": [
                {"variable": "?r", "type": "rover"},
                {"variable": "?w", "type": "waypoint"},
            ],
            "desc": "Optional (str)",
        }


class ActionPrecondition(BaseModel):
    """
    Expected JSON format (example):
    {
        "conditions": [
            "(at ?r ?from)",
            {"operator": "not", "condition": "(busy ?r)"}
        ],
        "desc": "Rover must be at the start location and not busy"
    }
    """

    tag: ClassVar[tuple] = ("preconditions", "preconds", "precondition")
    conditions: List[LogicalCondition] = Field(default_factory=list)
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "conditions": [
                "(at ?r ?l)",
                "(>= (battery-level ?r) 20.0)",
                {"operator": "not", "condition": "(busy ?r)"},
                {
                    "quantifier": "forall",
                    "parameters": [{"variable": "?w", "type": "waypoint"}],
                    "conditions": ["(visited ?w)"],
                },
            ],
            "desc": "Optional (str)",
        }
        
class ConditionalEffect(BaseModel):
    """
    Expected JSON format (example):
    {
        "condition": ["(has-payload ?r)"],
        "effect": {
            "add": ["(payload-delivered)"],
            "delete": [],
            "numeric": []
        },
        "desc": "If it has a payload, it is delivered"
    }
    """

    tag: ClassVar[tuple] = ("conditional_effects", "conditional_effect")
    condition: List[LogicalCondition]
    effect: Dict[
        str, List[LogicalCondition]
    ]  # e.g., {"add": [], "delete": [], "numeric": []}
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "condition": ["(has-rock-sample ?r)"],
            "effect": {
                "add": ["(carrying-heavy-load ?r)"],
                "delete": [],
            },
            "desc": "Triggers when rover carries a rock sample",
        }

class ActionEffect(BaseModel):
    """
    Expected JSON format (example):
    {
        "add": ["(at ?r ?to)"],
        "delete": ["(at ?r ?from)"],
        "desc": "Optional description"
    }
    """

    tag: ClassVar[tuple] = ("effects", "effect")
    add: List[LogicalCondition] = Field(default_factory=list)
    delete: List[LogicalCondition] = Field(default_factory=list)
    #conditional: List[ConditionalEffect] = Field(default_factory=list)
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "add": ["(at ?r ?to)"],
            "delete": ["(at ?r ?from)"],
            "desc": "Optional (str)",
        }


class Action(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "drive",
        "params": [
            {"variable": "?r", "type": "rover"},
            {"variable": "?from", "type": "location"}
        ],
        "preconditions": {
            "conditions": ["(at ?r ?from)"],
            "desc": null
        },
        "effects": {
            "add": [],
            "delete": []
        },
        "desc": "Classical action to drive"
    }
    """

    tag: ClassVar[tuple] = ("actions", "action","ACTIONS","ACTION")
    name: str
    params: List[Parameter]
    preconditions: ActionPrecondition = Field(default_factory=ActionPrecondition)
    effects: ActionEffect = Field(default_factory=ActionEffect)
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "name": "move-rover",
            "params": [
                {"variable": "?r", "type": "rover"},
                {"variable": "?from", "type": "waypoint"},
                {"variable": "?to", "type": "waypoint"},
            ],
            "preconditions": {
                "conditions": [
                    "(at ?r ?from)",
                    {"operator": "not", "condition": "(= ?from ?to)"},
                ],
                "desc": "Optional (str)",
            },
            "effects": {
                "add": ["(at ?r ?to)"],
                "delete": ["(at ?r ?from)"],
                # "conditional": [
                #     {
                #         "condition": ["(has-rock-sample ?r)"],
                #         "effect": {
                #             "add": ["(carrying-heavy-load ?r)"],
                #             "delete": [],
                #         },
                #     }
                # ],
                "desc": "Optional (str)",
            },
            "desc": "Optional (str)",
        }

class DomainDetails(BaseModel):
    """
    Root model for parsing a complete PDDL domain.
    Expected JSON format (truncated example):
    {
        "name": "domain-name",
        "requirements": [":strips", ":typing"],
        "types": [
            {"name": "type_1", "parent": "object"}
        ],
        "constants": [...],
        "predicates": [...],
        "actions": [...],
    }
    """

    tag: ClassVar[tuple] = ("domain", "environment")
    name: str
    desc: Optional[str] = None
    domain_pddl: Optional[str] = None  # optional raw PDDL string for whole domain

    # meta-data
    requirements: List[Requirement] = Field(default_factory=list)
    types: List[PDDLType] = Field(default_factory=list)
    constants: List[Constant] = Field(default_factory=list)

    # state variables
    predicates: List[Predicate] = Field(default_factory=list)

    # standard and durative actions
    actions: List[Action] = Field(default_factory=list)

class DurativeAction(BaseModel):
    pass
class Function(BaseModel):
    pass
class Event(BaseModel):
    pass
class Process(BaseModel):
    pass
class Metric(BaseModel):
    pass
class DerivedPredicate(BaseModel):
    pass
class DurativeActionConditions(BaseModel):
    pass
class DurativeActionEffect(BaseModel):
    pass
class Constraint(BaseModel):
    pass
class TimedFact(BaseModel):
    pass


# ---------------------------------------------------------------------------
# PDDL PROBLEM CLASSES
# ---------------------------------------------------------------------------

"""
LogicalCondition represents a single condition in the initial state. 
This allows a mix of standard PDDL strings and PDDL 2.2 Timed Initial Literals (TILs).

    1. Standard Facts & Numeric Assignments (str):
        "(at rover1 waypoint1)"
        "(= (battery rover1) 100)"
        
    2. Timed Initial Literals / Fluents (Dict):
        # Triggers a fact at a specific time during the plan execution
        {
            "time": 15.5,
            "fact": "(communications-blackout)"
        }
"""


class PDDLObject(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "rover1",
        "type": "rover",
        "desc": "Instance of a rover"
    }
    """

    tag: ClassVar[tuple] = ("objects", "object")
    name: str  # e.g., "r1"
    type: str  # e.g., "rover"
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {"name": "rover1", "type": "rover", "desc": "Instance of a rover"}


class InitialState(BaseModel):
    """
    Expected JSON format (example):
    {
        "facts": [
            "(at rover1 loc1)",
            "(= (battery-level rover1) 100)"
        ],
        "timed_facts": [],
        "desc": "Starting state"
    }
    """

    tag: ClassVar[tuple] = ("initial", "initial_states", "initial_state", "init","INIT","INITIAL_STATES","INITIAL_STATE")
    facts: List[LogicalCondition] = Field(default_factory=list)
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "facts": [
                "(at rover1 waypoint0)",
                "(= (battery-level rover1) 100.0)",
                "(has-power rover1)",
                "(calibrated camera1)",
                "(connected waypoint0 waypoint1)",
            ],
            "desc": "Initial deployment state of the rover",
        }


class GoalState(BaseModel):
    """
    Expected JSON format (example):
    {
        "conditions": [
            "(at rover1 loc2)",
            "(data-transmitted)"
        ],
        "desc": "Target state"
    }
    """

    tag: ClassVar[tuple] = ("goal", "goal_states", "goal_state", "goals","GOAL","GOAL_STATES","GOAL_STATE")
    conditions: List[LogicalCondition] = Field(default_factory=list)
    desc: Optional[str] = None

    @classmethod
    def _example(cls) -> dict:
        return {
            "conditions": [
                "(at rover1 waypoint3)",
                "(data-transmitted)",
                {"operator": "not", "condition": "(has-no-power rover1)" },
            ],
            "desc": "Rover must reach waypoint3 and transmit data",
        }



class ProblemDetails(BaseModel):
    """
    Expected JSON format (truncated example):
    {
        "name": "prob1",
        "domain_name": "rover_domain",
        "objects": [{"name": "rover1", "type": "rover"}],
        "initial_state": {"facts": [...], "timed_facts": [...]},
        "goal_state": {"conditions": [...]}
    }
    """

    tag: ClassVar[tuple] = ("problem", "task")
    name: str
    domain_name: str
    desc: Optional[str] = None
    problem_pddl: Optional[str] = None  # optional raw PDDL string for whole problem

    # typed object instances
    objects: List[PDDLObject] = Field(default_factory=list)
    initial_state: InitialState = Field(default_factory=InitialState)
    goal_state: GoalState = Field(default_factory=GoalState)

# ---------------------------------------------------------------------------
# CUSTOM CLASSES
# ---------------------------------------------------------------------------

class NLAction(BaseModel): # because buildctx for formalizing Actions only parses pydantic models
    action_name : str
    action_description : str

class NLDomainSummary(BaseModel): # because buildctx for formalizing components only parses pydantic models
    tag: ClassVar[tuple] = ("domain_summary", "summary")
    domain_summary : str

class NLSemanticValidation(BaseModel): # because buildctx for formalizing components only parses pydantic models
    tag: ClassVar[tuple] = ("semantic_validation", "semantic")
    semantic_validation : str

class PlanAction(BaseModel):
    """
    Expected JSON format (example):
    {
        "name": "drive",
        "params": [
            {"name": "car", "type": "vehicle"},
            {"name": "driver", "type": "person"}
        ],
        "desc": "Classical action to drive"
    }
    """
    tag: ClassVar[tuple] = ("plan_actions", "plan_action")
    name: str
    params: List[Constant]
    desc: str

class Plan(BaseModel):
    plan_actions: List[PlanAction]


#### REVISE! 
class PlanActionDetails(BaseModel):
    """
    name: name of action
    arguments: dict of arg position to tuple of lists: arg name(s) and arg type(s)
    """
    tag: ClassVar[tuple] = ("plan_actions_details", "plan_action_details")
    name: str
    arguments : Dict[int, tuple[Set[str],Set[str]]] = Field(default_factory=dict)
    desc: Set[str]

class PartialAction(BaseModel):
    tag: ClassVar[tuple] = ("partial_actions", "partial_action")
    name: str
    params: List[Parameter]
    desc: str


class PlanDetails(BaseModel):
    """
    Root model for parsing a complete PDDL plan.
    Expected JSON format (truncated example):
    {
        "name": "plan-name",
        "plan_actions": [...],
 
    }
    """
    tag: ClassVar[tuple] = ("plan", "result")
    name: str
    desc: Optional[str] = None
    plan_pddl: Optional[str] = None  # optional raw PDDL string for whole plan

    plan_actions: List[PlanAction] = Field(default_factory=list)
    plan_actions_details : Dict[str, Dict[int, PlanActionDetails]] = Field(default_factory=dict)
    partial_actions: List[PartialAction] = Field(default_factory=list)
    types: List[PDDLType] = Field(default_factory=list)
    constants: List[Constant] = Field(default_factory=list)
