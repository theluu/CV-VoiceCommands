"""Lấy các đối tượng dùng chung từ app.state (để test thay được bằng thư mục tạm)."""
from fastapi import Request

from ..config import Settings
from ..core.dataset import DatasetStore
from ..core.jobs import JobManager
from ..core.registry import ModelRegistry


def get_store(request: Request) -> DatasetStore:
    return request.app.state.store


def get_cfg(request: Request) -> Settings:
    return request.app.state.settings


def get_jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry
