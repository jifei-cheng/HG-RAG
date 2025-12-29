from dotenv import dotenv_values

class Config:
    """
    Configuration management class that loads environment variables from .env file.
    """
    _config = dotenv_values(".env")

    @classmethod
    def get(cls, key, default=None):
        """
        Get a configuration value by key.
        
        Args:
            key (str): The configuration key.
            default (Any, optional): Default value if key is not found. Defaults to None.
            
        Returns:
            str: The configuration value.
        """
        return cls._config.get(key, default)

    @classmethod
    def all(cls):
        """
        Get all configuration values.
        
        Returns:
            dict: Dictionary containing all configuration values.
        """
        return cls._config
