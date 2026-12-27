# MPC Configuration

This file contains the configuration settings for the MPC alternative.

## Parameters
- **use_ros**: Boolean indicating whether to use ROS integration.
- **gradient_method**: String specifying the gradient method ('analytic' or 'numeric').
- **unicycle_constraints**: Dictionary containing constraints for the unicycle model.

## Example Configuration
```python
mpc_config = {
    'use_ros': True,
    'gradient_method': 'analytic',
    'unicycle_constraints': {
        'max_speed': 1.0,
        'max_acceleration': 0.5
    }
}
```