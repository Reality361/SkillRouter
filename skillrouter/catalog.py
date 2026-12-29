"""Read metadata and resolve catalog dependencies."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._-]*")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def names(values, field):
    if not isinstance(values, list) or any(
        not isinstance(value, str) or not IDENTIFIER.fullmatch(value) for value in values
    ):
        raise ValueError(f"{field} must be a list of lowercase identifiers")
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True)
class Skill:
    id: str
    description: str
    tokens: int
    tags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, row):
        if not isinstance(row, dict):
            raise ValueError("each skill must be an object")
        skill_id, description, tokens = (
            row.get("id"), row.get("description"), row.get("tokens")
        )
        if not isinstance(skill_id, str) or not IDENTIFIER.fullmatch(skill_id):
            raise ValueError("skill id must be a lowercase identifier")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{skill_id}: description must be nonempty")
        if type(tokens) is not int or tokens < 1:
            raise ValueError(f"{skill_id}: tokens must be a positive integer")
        return cls(skill_id, description, tokens, *(
            names(row.get(field, []), f"{skill_id}.{field}")
            for field in ("tags", "requires", "depends_on")
        ))


class Catalog:
    def __init__(self, skills):
        self.skills = {}
        for skill in skills:
            if skill.id in self.skills:
                raise ValueError(f"duplicate skill: {skill.id}")
            self.skills[skill.id] = skill

        self.closures = {}
        visiting = set()

        def resolve(skill_id):
            if skill_id in self.closures:
                return self.closures[skill_id]
            if skill_id in visiting:
                raise ValueError(f"dependency cycle at {skill_id}")
            if skill_id not in self.skills:
                raise ValueError(f"unknown dependency: {skill_id}")
            visiting.add(skill_id)
            closure = {skill_id}
            for dependency in self.skills[skill_id].depends_on:
                closure.update(resolve(dependency))
            visiting.remove(skill_id)
            self.closures[skill_id] = frozenset(closure)
            return self.closures[skill_id]

        for skill_id in self.skills:
            resolve(skill_id)

    @classmethod
    def from_file(cls, path):
        rows = read_json(path)
        if not isinstance(rows, list):
            raise ValueError("catalog must be a JSON array")
        return cls(Skill.from_dict(row) for row in rows)

    def cost(self, skill_ids):
        return sum(self.skills[skill_id].tokens for skill_id in skill_ids)

    def load_order(self, skill_ids):
        return sorted(skill_ids, key=lambda skill_id: (len(self.closures[skill_id]), skill_id))
