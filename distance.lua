-- Reuse OSRM's car access, direction and turn-restriction rules.
package.path = "/opt/?.lua;" .. package.path
local car = dofile("/opt/car.lua")
local car_setup = car.setup
local car_way = car.process_way
local road_class = {
    motorway = true, motorway_link = true,
    trunk = true, trunk_link = true,
    primary = true, primary_link = true,
    secondary = true, secondary_link = true,
    tertiary = true, tertiary_link = true,
    unclassified = true, residential = true,
    living_street = true, service = true
}

function car.setup()
    local profile = car_setup()
    profile.properties.weight_name = "distance"
    return profile
end

function car.process_way(profile, way, result, relations)
    local highway = way:get_value_by_key("highway")
    if road_class[highway] and way:get_value_by_key("route") ~= "ferry" then
        car_way(profile, way, result, relations)
    end
end

return car
