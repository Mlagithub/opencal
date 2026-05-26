#ifndef OPENCAL_STUDIO_IMODEL_DESCRIPTOR_HPP
#define OPENCAL_STUDIO_IMODEL_DESCRIPTOR_HPP

#include "Parameter.hpp"
#include <vector>
#include <string>

namespace OpenCAL_Studio {

class IModelDescriptor {
public:
    virtual ~IModelDescriptor() = default;

    virtual std::string getModelName() const = 0;
    virtual std::string getModelDescription() const = 0;
    
    virtual std::vector<Parameter> getParameters() = 0;
    
    // Callback if the UI needs to trigger a full reset of the model
    virtual void resetModel() = 0;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_IMODEL_DESCRIPTOR_HPP
