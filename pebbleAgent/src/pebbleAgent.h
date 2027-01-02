#pragma once

#include <RocketForgeInference/Agents/Agent.h>

class pebbleTrainingAgent : public Agent
{
public:
	pebbleTrainingAgent();

	std::unique_ptr<Agent> Clone() const override { return std::make_unique<pebbleTrainingAgent>(*this); }
};
