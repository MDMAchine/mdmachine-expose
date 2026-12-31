// EXPOSE slice 4: plugin factory. The role comes from the target's compile
// definition: EXPOSE_ROLE_RETURN=1 builds EXPOSE Return, otherwise EXPOSE Send.
#include "ExposeProcessor.h"

#ifndef EXPOSE_ROLE_RETURN
#define EXPOSE_ROLE_RETURN 0
#endif

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new ExposeProcessor(EXPOSE_ROLE_RETURN ? expose::frame::Role::Return : expose::frame::Role::Send);
}
