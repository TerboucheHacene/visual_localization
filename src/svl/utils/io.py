import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Union

import yaml

PathLike = Union[str, Path]


class Parser(ABC):
    """Abstract class for configuration/data parsers."""

    @staticmethod
    @abstractmethod
    def load(file: PathLike) -> Dict[str, Any]:
        """Load data from a file.

        Parameters
        ----------
        file : Union[str, Path]
            file path

        Returns
        -------
        Dict[str, Any]
            loaded data
        """

    @staticmethod
    @abstractmethod
    def dump(data: Dict[str, Any], file: PathLike) -> None:
        """Dump data to a file.

        Parameters
        ----------
        data : Dict[str, Any]
            data to dump
        file : Union[str, Path]
            file path
        """


class YamlParser(Parser):
    """YAML parser."""

    @staticmethod
    def load(file: PathLike) -> Dict[str, Any]:
        with open(file, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return data if data is not None else {}

    @staticmethod
    def dump(data: Dict[str, Any], file: PathLike) -> None:
        with open(file, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle)

    @staticmethod
    def load_yaml(yaml_file: PathLike) -> Dict[str, Any]:
        return YamlParser.load(yaml_file)

    @staticmethod
    def dump_yaml(data: Dict[str, Any], yaml_file: PathLike) -> None:
        YamlParser.dump(data, yaml_file)


class JsonParser(Parser):
    """JSON parser."""

    @staticmethod
    def load(file: PathLike) -> Dict[str, Any]:
        with open(file, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def dump(data: Dict[str, Any], file: PathLike) -> None:
        with open(file, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    @staticmethod
    def load_json(json_file: PathLike) -> Dict[str, Any]:
        return JsonParser.load(json_file)

    @staticmethod
    def dump_json(data: Dict[str, Any], json_file: PathLike) -> None:
        JsonParser.dump(data, json_file)
