cmake_minimum_required(VERSION 3.10)

project(pebble)

add_subdirectory(pebbleAgent)
target_sources(Agents INTERFACE $<TARGET_OBJECTS:pebbleAgent>)

if(NOT RLBOT)
    add_subdirectory(pebbleTrainingPlan)
    target_sources(TrainingPlans INTERFACE $<TARGET_OBJECTS:pebbleTrainingPlan>)
endif()
