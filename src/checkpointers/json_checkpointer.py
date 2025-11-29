"""JSON-based checkpointer for LangGraph state persistence."""

import json
from pathlib import Path
from typing import Any, Iterator, Sequence
from datetime import datetime

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    ChannelVersions,
)


class JsonCheckpointer(BaseCheckpointSaver):
    """Save checkpoints to JSON files.
    
    This checkpointer persists state updates to JSON files, allowing
    for simple file-based checkpoint storage and retrieval.
    
    Args:
        checkpoint_dir: Directory path where checkpoint files will be stored.
            Defaults to "./checkpoints".
    """
    
    def __init__(self, checkpoint_dir: str = "./checkpoints", **kwargs):
        """Initialize the JSON checkpointer.
        
        Args:
            checkpoint_dir: Directory path where checkpoint files will be stored.
            **kwargs: Additional arguments passed to BaseCheckpointSaver.
        """
        super().__init__(**kwargs)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_thread_id(self, config: RunnableConfig) -> str | None:
        """Extract thread ID from configuration."""
        return config.get("configurable", {}).get("thread_id")
    
    def _get_checkpoint_id(self, config: RunnableConfig) -> str | None:
        """Extract checkpoint ID from configuration."""
        return config.get("configurable", {}).get("checkpoint_id")
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """Convert an object to JSON-serializable format.
        
        Handles common types including LangChain message objects and Pydantic models.
        """
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        # Handle Pydantic models
        if hasattr(obj, "model_dump"):
            return self._make_json_serializable(obj.model_dump())
        # Handle objects with dict representation
        if hasattr(obj, "__dict__"):
            return self._make_json_serializable(obj.__dict__)
        # For other types, convert to string representation
        return str(obj)
    
    def _serialize_checkpoint(self, checkpoint: Checkpoint) -> dict[str, Any]:
        """Serialize checkpoint to JSON-serializable format."""
        return {
            "v": checkpoint["v"],
            "id": checkpoint["id"],
            "ts": checkpoint["ts"],
            "channel_values": self._make_json_serializable(checkpoint["channel_values"]),
            "channel_versions": checkpoint["channel_versions"],
            "versions_seen": checkpoint["versions_seen"],
            "updated_channels": checkpoint.get("updated_channels"),
        }
    
    def _deserialize_checkpoint(self, data: dict[str, Any]) -> Checkpoint:
        """Deserialize checkpoint from JSON data.
        
        Note: Channel values are returned as-is from JSON. LangGraph will handle
        proper deserialization when the checkpoint is used.
        """
        checkpoint: Checkpoint = {
            "v": data["v"],
            "id": data["id"],
            "ts": data["ts"],
            "channel_values": data["channel_values"],
            "channel_versions": data["channel_versions"],
            "versions_seen": data["versions_seen"],
            "updated_channels": data.get("updated_channels"),
        }
        return checkpoint
    
    def _get_checkpoint_file_path(self, thread_id: str, checkpoint_id: str) -> Path:
        """Get the file path for a checkpoint."""
        return self.checkpoint_dir / f"{thread_id}_{checkpoint_id}.json"
    
    def _get_writes_file_path(self, thread_id: str, checkpoint_id: str, task_id: str) -> Path:
        """Get the file path for writes associated with a checkpoint."""
        # Create a writes subdirectory
        writes_dir = self.checkpoint_dir / "writes"
        writes_dir.mkdir(parents=True, exist_ok=True)
        return writes_dir / f"{thread_id}_{checkpoint_id}_{task_id}.json"
    
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save checkpoint to JSON file.
        
        Args:
            config: Configuration for the checkpoint.
            checkpoint: The checkpoint to store.
            metadata: Additional metadata for the checkpoint.
            new_versions: New channel versions as of this write.
        
        Returns:
            Updated configuration after storing the checkpoint.
        """
        thread_id = self._get_thread_id(config)
        checkpoint_id = checkpoint["id"]
        
        if not thread_id:
            raise ValueError("thread_id must be provided in config.configurable")
        
        checkpoint_file = self._get_checkpoint_file_path(thread_id, checkpoint_id)
        
        # Serialize checkpoint data
        serialized_checkpoint = self._serialize_checkpoint(checkpoint)
        
        # Prepare data to save
        checkpoint_data = {
            "thread_id": thread_id,
            "checkpoint_id": checkpoint_id,
            "timestamp": datetime.now().isoformat(),
            "checkpoint": serialized_checkpoint,
            "metadata": metadata,
            "new_versions": new_versions,
        }
        
        # Write to file
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint_data, f, indent=2, default=str)
        
        # Update config with checkpoint_id
        updated_config = config.copy()
        if "configurable" not in updated_config:
            updated_config["configurable"] = {}
        updated_config["configurable"]["checkpoint_id"] = checkpoint_id
        
        return updated_config
    
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Load checkpoint from JSON file.
        
        Args:
            config: Configuration specifying which checkpoint to retrieve.
        
        Returns:
            The requested checkpoint tuple, or None if not found.
        """
        thread_id = self._get_thread_id(config)
        checkpoint_id = self._get_checkpoint_id(config)
        
        if not thread_id:
            return None
        
        # If checkpoint_id is specified, load that specific checkpoint
        if checkpoint_id:
            checkpoint_file = self._get_checkpoint_file_path(thread_id, checkpoint_id)
            if not checkpoint_file.exists():
                return None
            
            with open(checkpoint_file, "r") as f:
                data = json.load(f)
        else:
            # Find latest checkpoint for this thread
            checkpoint_files = sorted(
                self.checkpoint_dir.glob(f"{thread_id}_*.json"),
                reverse=True,
            )
            
            if not checkpoint_files:
                return None
            
            with open(checkpoint_files[0], "r") as f:
                data = json.load(f)
                checkpoint_id = data["checkpoint_id"]
        
        # Deserialize checkpoint
        checkpoint = self._deserialize_checkpoint(data["checkpoint"])
        metadata = data["metadata"]
        
        # Reconstruct config
        checkpoint_config = config.copy()
        if "configurable" not in checkpoint_config:
            checkpoint_config["configurable"] = {}
        checkpoint_config["configurable"]["checkpoint_id"] = checkpoint_id
        
        return CheckpointTuple(
            config=checkpoint_config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=None,
        )
    
    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints for a thread.
        
        Args:
            config: Base configuration for filtering checkpoints.
            filter: Additional filtering criteria (not fully implemented).
            before: List checkpoints created before this configuration.
            limit: Maximum number of checkpoints to return.
        
        Yields:
            Checkpoint tuples matching the criteria.
        """
        if not config:
            return
        
        thread_id = self._get_thread_id(config)
        if not thread_id:
            return
        
        # Find all checkpoints for this thread
        checkpoint_files = sorted(
            self.checkpoint_dir.glob(f"{thread_id}_*.json"),
            reverse=True,  # Most recent first
        )
        
        # Apply before filter if specified
        if before:
            before_checkpoint_id = self._get_checkpoint_id(before)
            if before_checkpoint_id:
                # Filter to only checkpoints before this one
                checkpoint_files = [
                    f for f in checkpoint_files
                    if f.stem.split("_", 1)[1] < before_checkpoint_id
                ]
        
        # Apply limit
        if limit:
            checkpoint_files = checkpoint_files[:limit]
        
        # Load and yield checkpoints
        for checkpoint_file in checkpoint_files:
            try:
                with open(checkpoint_file, "r") as f:
                    data = json.load(f)
                
                # Apply filter if specified
                if filter:
                    # Simple filter matching on metadata keys
                    metadata = data["metadata"]
                    if not all(
                        metadata.get(k) == v for k, v in filter.items()
                    ):
                        continue
                
                # Deserialize checkpoint
                checkpoint = self._deserialize_checkpoint(data["checkpoint"])
                metadata = data["metadata"]
                
                # Reconstruct config
                checkpoint_config = config.copy()
                if "configurable" not in checkpoint_config:
                    checkpoint_config["configurable"] = {}
                checkpoint_config["configurable"]["checkpoint_id"] = data["checkpoint_id"]
                
                yield CheckpointTuple(
                    config=checkpoint_config,
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=None,
                )
            except Exception:
                # Skip corrupted files
                continue
    
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint.
        
        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store (tuples of channel name and value).
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.
        """
        thread_id = self._get_thread_id(config)
        checkpoint_id = self._get_checkpoint_id(config)
        
        if not thread_id or not checkpoint_id:
            # Can't store writes without thread_id and checkpoint_id
            return
        
        writes_file = self._get_writes_file_path(thread_id, checkpoint_id, task_id)
        
        # Serialize writes
        serialized_writes = [
            (channel_name, self._make_json_serializable(value))
            for channel_name, value in writes
        ]
        
        writes_data = {
            "thread_id": thread_id,
            "checkpoint_id": checkpoint_id,
            "task_id": task_id,
            "task_path": task_path,
            "timestamp": datetime.now().isoformat(),
            "writes": serialized_writes,
        }
        
        # Write to file
        with open(writes_file, "w") as f:
            json.dump(writes_data, f, indent=2, default=str)
    
    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints and writes associated with a specific thread ID.
        
        Args:
            thread_id: The thread ID whose checkpoints should be deleted.
        """
        # Delete checkpoint files
        checkpoint_files = list(self.checkpoint_dir.glob(f"{thread_id}_*.json"))
        for checkpoint_file in checkpoint_files:
            try:
                checkpoint_file.unlink()
            except Exception:
                # Continue even if some files can't be deleted
                pass
        
        # Delete writes files
        writes_dir = self.checkpoint_dir / "writes"
        if writes_dir.exists():
            writes_files = list(writes_dir.glob(f"{thread_id}_*.json"))
            for writes_file in writes_files:
                try:
                    writes_file.unlink()
                except Exception:
                    # Continue even if some files can't be deleted
                    pass

