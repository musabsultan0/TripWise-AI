FEATURES = [
    "origin_city", "destination", "distance_km", "duration_days", "travellers",
    "season", "transport_mode", "hotel_category", "meal_plan", "activity_level",
    "advance_booking_days"
]
TARGETS = ["transport_cost_inr", "hotel_cost_inr", "food_cost_inr", "activities_cost_inr"]
CATEGORICAL = ["origin_city", "destination", "season", "transport_mode", "hotel_category", "meal_plan", "activity_level"]
NUMERIC = ["distance_km", "duration_days", "travellers", "advance_booking_days"]
