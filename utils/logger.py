"""
Logging utility for the application.
"""

from typing import Optional
import sys


class Logger:
    """Simple logger that can be replaced with proper logging module."""
    
    def __init__(self, verbose: bool = True, output_stream=sys.stdout):
        self.verbose = verbose
        self.output_stream = output_stream
    
    def info(self, message: str) -> None:
        """Log info message."""
        if self.verbose:
            print(message, file=self.output_stream)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        if self.verbose:
            print(f"[DEBUG] {message}", file=self.output_stream)
    
    def error(self, message: str) -> None:
        """Log error message."""
        print(f"[ERROR] {message}", file=sys.stderr)
    
    def separator(self, length: int = 70, char: str = "=") -> None:
        """Print separator line."""
        if self.verbose:
            self.info(char * length)
    
    def subseparator(self, length: int = 60, char: str = "-") -> None:
        """Print sub-separator line."""
        if self.verbose:
            self.info(char * length)


class NullLogger:
    """Null logger that suppresses all output."""
    
    def info(self, message: str) -> None:
        pass
    
    def debug(self, message: str) -> None:
        pass
    
    def error(self, message: str) -> None:
        pass
    
    def separator(self, length: int = 70, char: str = "=") -> None:
        pass
    
    def subseparator(self, length: int = 60, char: str = "-") -> None:
        pass

