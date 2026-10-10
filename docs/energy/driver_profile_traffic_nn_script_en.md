# Three-Minute Presentation Script

Good morning. Our current model separates driver behavior from vehicle physics.

We use three behavior classes: Eco, Normal, and Aggressive. Eco drivers have a lower target-speed ratio, slower acceleration, earlier coasting, and less speed variation. Aggressive drivers are closer to the available speed limit, accelerate and brake more strongly, coast later, and have more speed variation. These settings first create different speed traces.

For the route-level linear model, all three classes use the same ten features, including distance, average speed, aerodynamic speed, weight, cumulative climbing and descent, and positive acceleration work. We first fit a shared Ridge model and then fit strongly regularized profile residuals. This produces three coefficient tables without pretending that the truck has different drag or rolling resistance for different drivers.

The clearest coefficient difference is the positive-acceleration-work term. It is 0.814 for Eco, 0.817 for Normal, and 0.819 for Aggressive. However, most of the behavioral difference comes from the feature values, not from this small coefficient change. An aggressive trace normally has higher PKE, more positive acceleration work, and sometimes higher aerodynamic work.

On the held-out synthetic test, the partial-pooled model has an MAE of 0.447 kilowatt-hours and a MAPE of 1.41 percent. Three completely independent profile models perform worse, which supports partial pooling. Our existing small neural-network benchmark has slightly lower MAE, but worse RMSE, MAPE, and bias, so it is not the deployed energy model.

The next question is how to represent real traffic. Google Routes provides traffic-aware duration, static duration, the route polyline, and NORMAL, SLOW, or TRAFFIC_JAM intervals. It does not provide the truck's second-by-second speed. Therefore, we still need to generate possible speed traces.

The proposed neural network predicts traffic-conditioned positive acceleration intensity, which we call K-plus. It also predicts whether a congested segment is steady crawling or stop-and-go. This distinction matters because two trips can both average ten miles per hour. A steady crawl has low acceleration demand, while repeated zero-to-twenty-mile-per-hour cycles require new kinetic energy every time. With zero regenerative braking, the braking loss is not recovered.

The neural network will not replace Model F. It will generate possible traffic and driver traces first. Model F, or the three-profile linear model, will then calculate propulsion, and base electronics, ePTO, and HVAC will still be added as power times duration.

Initially, the new network should run only in shadow mode. We should compare it with the current rule-based generator and require at least two hundred real trips with saved Google traffic snapshots before considering deployment. This keeps the model physically interpretable while allowing traffic-dependent driving behavior to become more realistic.
