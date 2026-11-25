# Remove the outputs of test NAME from DIR
file(GLOB old "${DIR}/${NAME}.*")
if(old)
  file(REMOVE ${old})
endif()
