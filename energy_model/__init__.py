"""Reusable, dependency-light interface to the trained Model E energy surrogate.

Model E is a regression surrogate of the physics model in
``train_regression_enhanced.py``; it is not the physics model itself.
The coefficients are read from ``enhanced_training_results.json`` and are
never hand-maintained here.
"""
from .model_e import (  # noqa: F401
    COEFFICIENT_KEYS,
    MI2KM,
    TRAINING_DOMAIN,
    domain_violations,
    load_model_e,
    predict_model_e,
)

# Model F is intentionally additive rather than a replacement for the frozen
# Model E interface above.  It uses miles/mph and a no-regeneration,
# driver-aware simulation/training pipeline.
from .model_f import (  # noqa: F401
    DRIVER_PROFILES,
    FEATURE_NAMES as MODEL_F_FEATURE_NAMES,
    HVAC_MODES,
    MODEL_VERSION as MODEL_F_VERSION,
    DriverBehaviorParams,
    VehicleConfig,
    load_model_f,
    predict_driver_profile,
    predict_from_trace,
    simulate_trace_physics,
)

# Experimental route-summary alternative used for the controlled comparison
# with Model F.  Aliases avoid changing the established Model E/F names above.
from .model_e_driver import (  # noqa: F401
    FEATURE_NAMES as MODEL_E_DRIVER_FEATURE_NAMES,
    MODEL_VERSION as MODEL_E_DRIVER_VERSION,
    load_model_e_driver,
    predict_from_trace as predict_model_e_driver_from_trace,
)

# Production-selectable three-table synthetic route-summary surrogate.  Its
# profile differences are partial-pooled behavior effects, not different
# vehicle Cd/Cr/efficiency values.
from .model_e_profile import (  # noqa: F401
    MODEL_VERSION as MODEL_E_PROFILE_VERSION,
    PROFILE_NAMES as MODEL_E_PROFILE_NAMES,
    load_model_e_profile,
    predict_from_trace as predict_model_e_profile_from_trace,
    predict_nn_benchmark_from_features as predict_model_e_profile_nn_benchmark,
    predict_propulsion_from_features as predict_model_e_profile_propulsion,
)

# Real-trip driver classification, Google traffic snapshots, and the
# small-data calibration/prediction layer.  Drivers remain one of the three
# shared Eco/Normal/Aggressive behavior classes; no per-driver coefficients
# are fitted.
from .driver_history import (  # noqa: F401
    DRIVER_CLASSIFIER_VERSION,
    DriverClassification,
    HistoricalTrip,
    build_driver_classifications,
    classify_driver_history,
    extract_trip_behavior,
    load_driver_classifications,
)
from .driver_correction import (  # noqa: F401
    CORRECTION_FEATURES,
    CORRECTION_VERSION,
    fit_correction_model,
    identity_correction_artifact,
    load_correction_artifact,
    make_correction_record,
    predict_corrected_propulsion,
)
from .google_traffic import (  # noqa: F401
    GoogleRouteSnapshot,
    GoogleTrafficError,
    TrafficInterval,
    fetch_google_route_snapshot,
    parse_compute_routes_response,
)
from .driver_route import (  # noqa: F401
    DRIVER_ROUTE_VERSION,
    ENERGY_MODELS,
    generate_traffic_aware_trace,
    predict_driver_route,
    predict_driver_route_from_snapshot,
)
